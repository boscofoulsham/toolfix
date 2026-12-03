"""Labelled corpora: no false conversions, no edits beyond reported spans,
exact arguments, and README numbers that are computed here, not typed.

Four corpora of invented replies are normalised into one case list:

* ``corpus.py`` (mine), ``corpus_round2.py`` (mine, round 2);
* ``corpus_reviewer.py`` (round-2 reviewer) and ``corpus_reviewer3.py``
  (round-3 reviewer), both copied as the reviewers wrote them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import corpus
import corpus_reviewer
import corpus_reviewer3
import corpus_round2
from toolfix.formats import _END_TOKENS
from toolfix.repair import Options, repair_response

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_TOOLS = json.loads((ROOT / "examples" / "tools.json").read_text())
SAME = object()


@dataclass
class Case:
    source: str
    cid: str
    kind: str  # text | call | limit | unparsed
    content: str
    tools: list[dict[str, Any]]
    calls: list[tuple[str, dict[str, Any]]] | None = None
    #: expected content after repair. SAME: unchanged. For calls, None means
    #: "not specified" (only the calls are checked).
    after: Any = SAME
    finish: str = "stop"
    extra: dict[str, Any] | None = None
    limit_status: str = ""


#: Cases where toolfix now deliberately answers ``unparsed``: the Qwen3-Coder
#: XML value contains </parameter> or <parameter= text, which vLLM's own
#: parameter boundaries split; toolfix refuses rather than risk a redirected
#: or truncated write (review 3 N6). README Limits documents this.
DELIBERATELY_UNPARSED = {("reviewer2", "T15"), ("reviewer2", "T16"), ("reviewer3", "X15")}


def _think_stripped(content: str) -> str:
    return re.sub(r"\A(\s*)<think>.*?</think>[\r\n]*", r"\1", content, count=1, flags=re.S)


def load_cases() -> list[Case]:
    cases: list[Case] = []
    for i, c in enumerate(corpus.ORDINARY):
        cases.append(Case("mine", f"O{i}", "text", c, EXAMPLE_TOOLS))
    for i, (c, after) in enumerate(corpus.ORDINARY_WITH_REASONING):
        cases.append(Case("mine", f"OR{i}", "text", c, EXAMPLE_TOOLS, after=after))
    for i, c in enumerate(corpus.EXPLAINS):
        cases.append(Case("mine", f"E{i}", "text", c, EXAMPLE_TOOLS))
    for i, (c, calls, extra) in enumerate(corpus.CALLS):
        cases.append(Case("mine", f"C{i}", "call", c, EXAMPLE_TOOLS, calls=calls, after=None, extra=extra))
    for i, (c, status) in enumerate(corpus.KNOWN_LIMITS):
        cases.append(Case("mine", f"L{i}", "limit", c, EXAMPLE_TOOLS, limit_status=status))
    for source, mod in (("reviewer2", corpus_reviewer), ("round2", corpus_round2)):
        for cid, kind, content, expected, opts in mod.CASES:
            extra = {k: v for k, v in opts.items() if k == "reasoning_content"}
            tools = corpus_reviewer.TOOLS
            if kind in ("clean", "explain"):
                after = _think_stripped(content) if opts.get("expect_think_strip") else SAME
                cases.append(Case(source, cid, "text", content, tools, after=after, extra=extra))
            elif kind == "call":
                calls, rest = expected
                kind2 = "unparsed" if (source, cid) in DELIBERATELY_UNPARSED else "call"
                cases.append(Case(source, cid, kind2, content, tools, calls=calls, after=rest or "", extra=extra))
            elif kind == "limit":
                status = {"L01": "repaired", "L02": "repaired", "L03": "unchanged"}[cid]
                cases.append(Case(source, cid, "limit", content, tools, limit_status=status))
            else:
                cases.append(Case(source, cid, kind, content, tools))
    for c in corpus_reviewer3.C:
        cid, cat = c["id"], c["cat"]
        after = SAME if c["after"] is corpus_reviewer3.SAME else c["after"]
        common = {"tools": corpus_reviewer3.TOOLS, "finish": c["finish"]}
        if cat in ("ord", "expl"):
            cases.append(Case("reviewer3", cid, "text", c["content"], after=after, **common))
        elif cat == "call":
            kind = "unparsed" if ("reviewer3", cid) in DELIBERATELY_UNPARSED else "call"
            rest = None if after is SAME else (after or "")
            cases.append(Case("reviewer3", cid, kind, c["content"], calls=c["calls"], after=rest, **common))
        elif cat == "lim":
            status = {"LIM1": "repaired", "LIM2": "repaired", "LIM3": "unchanged"}[cid]
            cases.append(Case("reviewer3", cid, "limit", c["content"], limit_status=status, **common))
        elif cat == "unp":
            cases.append(Case("reviewer3", cid, "unparsed", c["content"], **common))
    return cases


CASES = load_cases()
IDS = [f"{c.source}-{c.cid}" for c in CASES]


def run_case(case: Case, opts: Options | None = None):
    message = {"role": "assistant", "content": case.content, **(case.extra or {})}
    resp = {"object": "chat.completion", "choices": [{"index": 0, "message": message, "finish_reason": case.finish}]}
    request = {"model": "m", "messages": [{"role": "user", "content": "go"}], "tools": case.tools}
    out = repair_response(request, resp, opts or Options())
    msg = out.response["choices"][0]["message"]
    got = [(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in msg.get("tool_calls") or []]
    return out, msg, got


def cut(text: str, spans: list[tuple[int, int]]) -> str:
    out, pos = [], 0
    for a, b in sorted(spans):
        out.append(text[pos:a])
        pos = max(pos, b)
    out.append(text[pos:])
    return "".join(out)


def verdict(case: Case) -> str:
    out, msg, got = run_case(case)
    content = msg.get("content") or ""
    if case.kind == "text":
        want = case.content if case.after is SAME else case.after
        if got:
            return "false-conversion"
        return "ok" if content == want else "content-changed"
    if case.kind == "call":
        if not got:
            return "missed"
        if got != [(n, a) for n, a in case.calls]:
            return "argument-damage"
        if case.after is not None and content != case.after:
            return "prose-changed"
        return "ok"
    if case.kind == "unparsed":
        return "ok" if not got and content == case.content else "touched"
    return out.status  # limit


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_corpus_case(case):
    v = verdict(case)
    if case.kind == "limit":
        assert v == case.limit_status
    else:
        assert v == "ok", (case.source, case.cid, v)


def test_corpus_sizes():
    kinds: dict[str, int] = {}
    for c in CASES:
        kinds[c.kind] = kinds.get(c.kind, 0) + 1
    assert kinds["text"] >= 100 and kinds["call"] >= 90


# -- minimal-edit property (review 3) ------------------------------------------

_ALLOWED_IN_CALL_REGION = re.compile(
    r"(?:\s+|"
    + _END_TOKENS.pattern
    + r"|<[｜|]tool[▁_]calls[▁_](?:begin|end)[｜|]>|<[｜|]end[▁_]of[▁_]sentence[｜|]>)*"
)
_REASONING_OPENERS = (
    "<think>",
    "<|channel>thought",
    "<|channel|>analysis<|message|>",
    "<|start|>assistant<|channel|>analysis",
)


def _string_values(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _string_values(v)
    elif isinstance(value, list):
        for v in value:
            yield from _string_values(v)


def _appears(value: str, source: str) -> bool:
    """An argument string is text the reply holds, after the format's own
    escaping only (JSON, Python literal, or raw for XML/Gemma values)."""
    forms = {
        value,
        json.dumps(value, ensure_ascii=False)[1:-1],
        json.dumps(value)[1:-1],
        repr(value)[1:-1],
        value.replace("\\", "\\\\").replace("'", "\\'"),
        value.replace("\r\n", "\n"),
        # JSON with unknown escapes kept literally (\d in a regex): toolfix keeps
        # the backslash, so the value's backslashes appear unescaped
        json.dumps(value, ensure_ascii=False)[1:-1].replace("\\\\", "\\"),
    }
    return any(f in source for f in forms)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_only_reported_spans_are_removed(case):
    for opts in (Options(), Options(strip_think=False)):
        out, msg, got = run_case(case, opts)
        after = msg.get("content") or ""
        removed = out.removed.get(0, [])
        assert after == cut(case.content, removed), "content changed outside the reported spans"
        call_spans = out.call_spans.get(0, [])
        for a, b in removed:
            piece = case.content[a:b]
            if a == 0 and piece.lstrip().startswith(_REASONING_OPENERS):
                continue  # the leading reasoning block (and its trailing line breaks)
            inside = [(x - a, y - a) for x, y in call_spans if a <= x and y <= b]
            rest = cut(piece, inside)
            assert _ALLOWED_IN_CALL_REGION.fullmatch(rest), f"removed text that is not call markup: {rest!r}"
        source = case.content + "".join((case.extra or {}).values())
        for _, args in got:
            for value in _string_values(args):
                assert _appears(value, source), f"argument not taken verbatim: {value!r}"


def test_lone_close_mode_corpus():
    for content, expected in corpus.LONE_CLOSE_REASONING:
        case = Case("mine", "lone", "text", content, EXAMPLE_TOOLS)
        out, msg, _ = run_case(case)
        assert out.status == "unchanged"
        out, msg, _ = run_case(case, Options(reasoning="lone-close"))
        assert msg["content"] == expected


def test_response_format_json_disables_whole_reply_conversion():
    content = corpus.KNOWN_LIMITS[0][0]
    resp = {"choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]}
    request = {"model": "m", "messages": [], "tools": EXAMPLE_TOOLS, "response_format": {"type": "json_object"}}
    assert repair_response(request, resp).status == "unchanged"


# -- README numbers are computed, not typed (review 3 L4) ----------------------


def corpus_table() -> str:
    counts: dict[str, int] = {}
    results: dict[str, dict[str, int]] = {}
    for case in CASES:
        counts[case.source] = counts.get(case.source, 0) + 1
        v = verdict(case)
        results.setdefault(case.kind, {})
        results[case.kind][v] = results[case.kind].get(v, 0) + 1
    text_n = sum(results["text"].values())
    call_n = sum(results["call"].values())
    unp_n = sum(results["unparsed"].values())
    lim_n = sum(results["limit"].values())
    prose = sum(1 for c in CASES if c.kind == "call" and c.after is not None)
    lines = [
        f"{len(CASES)} labelled replies: {counts['mine']} + {counts['round2']} of mine, "
        f"{counts['reviewer2']} from the round-2 reviewer and {counts['reviewer3']} from the round-3 reviewer.",
        "",
        "| Set | Replies | Result |",
        "| --- | --- | --- |",
        f"| Ordinary replies, and replies that explain or show calls, formats or tool definitions | {text_n} | "
        f"{results['text'].get('false-conversion', 0)} converted; "
        f"{results['text'].get('content-changed', 0)} changed beyond removing a leading reasoning block |",
        f"| Genuine calls written as text, every format | {call_n} | "
        f"{results['call'].get('ok', 0)} recovered with exactly the expected arguments; "
        f"the remaining prose is exact in all {prose} cases that specify it |",
        f"| Calls that must not be repaired (cut off, unknown tool, Qwen XML values containing parameter markup) | "
        f"{unp_n} | {results['unparsed'].get('ok', 0)} left untouched |",
        f"| Documented limits (see Limits) | {lim_n} | {results['limit'].get('repaired', 0)} converted, "
        f"{results['limit'].get('unchanged', 0)} left alone, as documented |",
    ]
    return "\n".join(lines)


def test_readme_corpus_numbers_are_current():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    table = corpus_table()
    assert table in readme, "README corpus table is stale; paste this:\n\n" + table


if __name__ == "__main__":  # print the table for the README
    print(corpus_table())
