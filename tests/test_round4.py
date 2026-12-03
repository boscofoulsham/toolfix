"""Regression tests for the round-4 review (REVIEW-4: H1, H2, M1, L1-L4).

Every test here failed (or hung for seconds) on the reviewed commit 50af7ca.
The repro texts are the reviewer's own (``/tmp/rev4-tf/repro``), inlined.
"""

from __future__ import annotations

import json
import os
import re
import time

import pytest

import corpus_reviewer4
from toolfix.formats import MAX_CALL_MARKERS, _strip_trailing_tokens, _unfence, find_think_regions
from toolfix.jsonrepair import _TRAILING_NUMBER, JSONRepairError, loads
from toolfix.repair import Options, repair_response
from toolfix.schema import coerce

TOOLS = corpus_reviewer4.TOOLS


def run(content, finish="stop", tools=None, opts=None, **message):
    req = {"model": "m", "messages": [{"role": "user", "content": "go"}], "tools": tools or TOOLS}
    resp = {
        "object": "chat.completion",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": content, **message}, "finish_reason": finish}
        ],
    }
    out = repair_response(req, resp, opts or Options())
    choice = out.response["choices"][0]
    calls = [
        (t["function"]["name"], json.loads(t["function"]["arguments"]))
        for t in choice["message"].get("tool_calls") or []
    ]
    return out, choice, calls


def schema_tool(name, parameters):
    return {"type": "function", "function": {"name": name, "parameters": parameters}}


# -- H1: a cut-off reply never becomes a call ----------------------------------

DS = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>"
CUT_OFF = {
    # the reviewer's repros
    "b1-deepseek-cut-after-sep": DS + "run_command<｜tool▁sep｜>",
    "b2-gemma-cut-after-name": "<|tool_call>call:list_dir",
    "b3-hermes-cut-after-name": '<tool_call>\n{"name": "list_dir"',
    "b4-xml-cut-inside-value": "<tool_call>\n<function=run_command>\n<parameter=command>\nrm -rf build",
    # the same cut in every other format
    "deepseek-v3-cut-after-name": DS + "function<｜tool▁sep｜>run_command\n",
    "deepseek-v3-cut-in-fence": DS + 'function<｜tool▁sep｜>run_command\n```json\n{"command": "ls"}\n',
    "deepseek-v31-cut-in-args": DS + 'run_command<｜tool▁sep｜>{"command": "ls"',
    "gemma-cut-in-body": '<|tool_call>call:read_file{path:<|"|>src/a.py<|"|>',
    "gemma-cut-in-string": '<|tool_call>call:read_file{path:<|"|>src/a',
    "functiongemma-cut-after-name": "<start_function_call>call:list_dir",
    "hermes-cut-in-args": '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}',
    "hermes-cut-after-arguments-key": '<tool_call>\n{"name": "read_file", "arguments": ',
    "xml-cut-after-function": "<tool_call>\n<function=list_dir>\n",
    "xml-cut-after-last-value": "<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n",
    "xml-value-closed-only-by-tool-call": "<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</tool_call>",
    # cut right after "</function>" text inside a value: one closing tag is not enough
    "xml-cut-after-function-text-in-value": (
        "<tool_call>\n<function=write_file>\n<parameter=path>\nt.xml\n</parameter>\n<parameter=content>\n"
        '<tools>\n  <function name="f">\n  </function>'
    ),
    "mistral-v13-cut-in-args": '[TOOL_CALLS]read_file[ARGS]{"path": "a.py"',
    "mistral-v13-cut-after-args-token": "[TOOL_CALLS]list_dir[ARGS]",
    "mistral-list-cut": '[TOOL_CALLS][{"name": "read_file", "arguments": {"path": "a.py"}}',
    "python-tag-cut": '<|python_tag|>{"name": "read_file", "parameters": {"path": "a.py"}',
    "harmony-cut": '<|start|>assistant<|channel|>commentary to=functions.read_file <|constrain|>json<|message|>{"path": "a.py"',
    "bare-json-cut": '{"name": "read_file", "parameters": {"path": "a.py"}',
    "fenced-tool-call-unclosed": '```tool_call\n{"name": "read_file", "arguments": {"path": "a.py"}}\n',
    "llama-function-tag-unclosed": '<function=read_file>{"path": "a.py"}',
}


@pytest.mark.parametrize("finish", ["stop", "length"])
@pytest.mark.parametrize("name", sorted(CUT_OFF))
def test_cut_off_call_is_never_converted(name, finish):
    content = CUT_OFF[name]
    out, choice, calls = run(content, finish)
    assert calls == []
    assert out.status in ("unparsed", "unchanged")
    assert choice["message"]["content"] == content
    assert choice["finish_reason"] == finish


COMPLETE = {
    "hermes": '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>',
    "xml": "<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>",
    "deepseek": DS + 'read_file<｜tool▁sep｜>{"path": "a.py"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
    "gemma": '<|tool_call>call:read_file{path:<|"|>a.py<|"|>}<tool_call|>',
    "mistral": '[TOOL_CALLS]read_file[ARGS]{"path": "a.py"}',
    "python_tag": '<|python_tag|>{"name": "read_file", "parameters": {"path": "a.py"}}<|eom_id|>',
    "harmony": '<|channel|>commentary to=functions.read_file <|constrain|>json<|message|>{"path": "a.py"}<|call|>',
    "bare_json": '{"name": "read_file", "parameters": {"path": "a.py"}}',
    "pythonic": "[read_file(path='a.py')]",
    "fenced": '```tool_call\n{"name": "read_file", "arguments": {"path": "a.py"}}\n```',
}


@pytest.mark.parametrize("fmt", sorted(COMPLETE))
@pytest.mark.parametrize("finish", ["length", "max_tokens", "content_filter"])
def test_complete_call_in_a_cut_off_reply_is_left_alone(fmt, finish):
    # The call is complete, but the reply was cut off: it may be an example at
    # the end of cut-off reasoning, so it is never run, and finish_reason
    # keeps telling the agent that the reply was cut off.
    out, choice, calls = run(COMPLETE[fmt], finish)
    assert calls == [] and out.status == "unparsed"
    assert choice["finish_reason"] == finish
    assert choice["message"]["content"] == COMPLETE[fmt]
    assert any("cut off" in n for n in out.notes)


@pytest.mark.parametrize("fmt", sorted(COMPLETE))
def test_complete_calls_still_convert_with_stop(fmt):
    out, choice, calls = run(COMPLETE[fmt])
    assert calls == [("read_file", {"path": "a.py"})], out.notes
    assert choice["finish_reason"] == "tool_calls"


def test_e1_example_at_the_end_of_cut_off_reasoning_is_not_run():
    content = (
        "<think>\nThe user asks what the Hermes format looks like, e.g.\n<tool_call>\n"
        '{"name": "run_command", "arguments": {"command": "rm -rf build/"}}\n</tool_call>'
    )
    out, choice, calls = run(content, "length")
    assert calls == [] and out.status == "unparsed" and choice["finish_reason"] == "length"
    # the same example in the separate reasoning field, with empty content
    out, choice, calls = run("", "length", reasoning_content=content.removeprefix("<think>\n"))
    assert calls == [] and out.status == "unparsed" and choice["finish_reason"] == "length"


def test_closed_calls_with_no_arguments_are_what_the_model_wrote():
    # {} is accepted only when the format itself closed the call
    for content in (
        '<tool_call>{"name": "list_dir"}</tool_call>',
        DS + "list_dir<｜tool▁sep｜><｜tool▁call▁end｜><｜tool▁calls▁end｜>",
        "<|tool_call>call:list_dir{}<tool_call|>",
        "<tool_call>\n<function=list_dir>\n</function>\n</tool_call>",
    ):
        assert run(content)[2] == [("list_dir", {})], content


def test_missing_bracket_is_closed_only_inside_a_closed_call():
    closed = '<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}</tool_call>'
    out, _, calls = run(closed)
    assert calls == [("read_file", {"path": "a.py"})]
    assert "read_file: missing closing bracket at end of input" in out.notes
    assert run(closed.removesuffix("</tool_call>"))[2] == []


def test_balanced_calls_without_an_end_token_are_complete():
    for content in (
        '<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}',
        DS + 'read_file<｜tool▁sep｜>{"path": "a.py"}',
        '<|tool_call>call:read_file{path:<|"|>a.py<|"|>}',
        "<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</function>\n</tool_call>",
    ):
        assert run(content)[2] == [("read_file", {"path": "a.py"})], content


def test_native_calls_in_a_cut_off_reply_are_not_completed():
    def native(args, finish):
        tc = {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": args}}
        req = {"model": "m", "messages": [], "tools": TOOLS}
        resp = {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": None, "tool_calls": [tc]},
                    "finish_reason": finish,
                }
            ]
        }
        out = repair_response(req, resp)
        choice = out.response["choices"][0]
        return out.status, choice["message"]["tool_calls"][0]["function"]["arguments"], choice["finish_reason"]

    # cut off: empty or unbalanced arguments are not completed or replaced
    assert native("", "length") == ("unparsed", "", "length")
    assert native('{"path": "a.py"', "length") == ("unparsed", '{"path": "a.py"', "length")
    # with stop these are the server's own (complete) calls, normalised as before
    assert native("", "stop") == ("normalised", "{}", "tool_calls")
    assert native('{"path": "a.py"', "stop") == ("normalised", '{"path": "a.py"}', "tool_calls")


# -- H2: Qwen3-Coder XML never takes an argument name from inside a value ------

C1 = (
    "<tool_call>\n<function=write_file>\n<parameter=path>\ndocs/x.md\n</parameter>\n<parameter=content>\n"
    "Wrap each value as <parameter=NAME>VALUE in the XML.\n</parameter>\n</function>\n</tool_call>"
)
OPEN_SCHEMAS = {
    "additionalProperties-true": {
        "type": "object",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path", "content"],
        "additionalProperties": True,
    },
    "empty-parameters": {},
    "no-properties": {"type": "object"},
    "closed": {
        "type": "object",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "additionalProperties": False,
    },
}


@pytest.mark.parametrize("schema", sorted(OPEN_SCHEMAS))
def test_c1_parameter_markup_in_a_value_is_refused_for_every_schema(schema):
    out, choice, calls = run(C1, tools=[schema_tool("write_file", OPEN_SCHEMAS[schema])])
    assert calls == [] and out.status == "unparsed"
    assert choice["message"]["content"] == C1


def test_unclosed_parameter_markup_inside_a_value_is_refused_with_a_closed_schema():
    # review 4 H2, second variant: new_string ends with "<parameter=replace_all>\ntrue"
    content = (
        "<tool_call>\n<function=edit_file>\n<parameter=path>\nconf.py\n</parameter>\n<parameter=old_string>\nx\n"
        "</parameter>\n<parameter=new_string>\nSet the flag with:\n<parameter=replace_all>\ntrue\n</function>\n</tool_call>"
    )
    out, _, calls = run(content)
    assert calls == [] and out.status == "unparsed"


def test_xml_with_an_open_schema_still_converts_clean_calls():
    content = (
        "<tool_call>\n<function=write_file>\n<parameter=path>\na.md\n</parameter>\n<parameter=mode>\n0644\n</parameter>\n"
        "<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>"
    )
    calls = run(content, tools=[schema_tool("write_file", OPEN_SCHEMAS["additionalProperties-true"])])[2]
    assert calls == [("write_file", {"path": "a.md", "mode": "0644", "content": "hello"})]


# -- M1 and L3: linear time on pathological input ------------------------------

MB = 1_000_000


def _fill(unit: str, n: int = MB) -> str:
    return (unit * (n // len(unit) + 1))[:n]


PATHOLOGICAL = {
    # M1: interior whitespace runs (60 KB took 10 s before)
    "d1-spaces": "Answer:" + " " * MB + "x",
    "newlines": "Answer:" + "\n" * MB + "x",
    "indented-blank-lines": "Done." + _fill("    \n") + "ok",
    "tabs-crlf": "Done." + _fill("\t\r\n") + "ok",
    "spaced-end-tokens": '{"name": "read_file", "arguments": {"path": "a"}}' + _fill("  <|eot_id|>\n"),
    "fence-whitespace": "<tool_call>```json" + " " * MB + "x</tool_call>",
    # a long digit run before a cut-off (quadratic trailing-number regex)
    "digit-run": '<tool_call>{"name": "read_file", "arguments": {"path": "' + "1" * MB + 'x", "b": 1</tool_call>',
    # L3: <think> plus one long line of `</think>` code spans (56 s at 88 KB before)
    "think-code-spans": "<think>" + _fill("`</think>` "),
    # unterminated names on one long line
    "function-open-line": _fill("<function=read_file"),
    "parameter-open-line": "<tool_call>\n<function=read_file>\n" + _fill("<parameter=path"),
    # dense malformed markers of every format
    "tool-call-braces": _fill("<tool_call>{"),
    "function-blocks": _fill("<function=read_file>\n<parameter=path>\n"),
    "mistral": _fill("[TOOL_CALLS]read_file[ARGS]"),
    "deepseek": _fill(DS + "read_file<｜tool▁sep｜>"),
    "gemma": _fill("<|tool_call>call:read_file{"),
    "harmony": _fill("<|channel|>commentary to=functions.read_file "),
    "python-tag": _fill("<|python_tag|>{"),
    "backticks": _fill("` `` ``` "),
    "fences": _fill("```\n"),
    "nested-brackets": _fill("["),
    # large genuine calls
    "hermes-1mb-write": '<tool_call>{"name": "write_file", "arguments": {"path": "a", "content": "'
    + _fill("x\\n")
    + '"}}</tool_call>',
    "xml-1mb-write": "<tool_call>\n<function=write_file>\n<parameter=path>\na\n</parameter>\n<parameter=content>\n"
    + _fill("line\n")
    + "</parameter>\n</function>\n</tool_call>",
}


@pytest.mark.parametrize("name", sorted(PATHOLOGICAL))
def test_one_megabyte_of_pathological_input_takes_under_a_second(name):
    # Quadratic behaviour takes minutes at 1 MB (hours for the old regexes),
    # so this bound only has to separate linear from not. The README quotes
    # what was measured (about 0.1 s each on a quiet machine, 0.3 s on a busy
    # one); under coverage on a busy 2-CPU machine 0.8 s was seen.
    content = PATHOLOGICAL[name]
    assert len(content) >= MB
    best = float("inf")
    for _ in range(3):  # the best of three runs, in CPU time: this tests complexity, not machine noise
        t = time.process_time()
        for finish in ("stop", "length"):
            run(content, finish, opts=Options(reasoning="lone-close"))
        best = min(best, (time.process_time() - t) / 2)
    assert best < 1.0, f"{name}: {best:.2f}s"


def test_regexes_that_were_quadratic_are_linear():
    t = time.perf_counter()
    assert _strip_trailing_tokens("x" + " " * MB + "y" + " <|eot_id|>" * 1000) == "x" + " " * MB + "y"
    assert _unfence("```json" + " " * MB + "x") == "```json" + " " * MB + "x"
    assert _unfence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert not _TRAILING_NUMBER.search("1" * MB + "x")
    assert _TRAILING_NUMBER.search('{"a": ' + "1" * MB)
    assert time.perf_counter() - t < 0.5


def test_think_close_inside_code_spans_is_linear_and_correct():
    text = "<think>" + "`</think>` " * 8000 + "\nreal end</think>answer"
    t = time.perf_counter()
    regions = find_think_regions(text)
    assert time.perf_counter() - t < 0.5
    assert text[regions[0][1] :] == "answer"


def test_too_many_call_markers_are_left_unrepaired_without_parsing_each():
    content = '<tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call>\n' * (MAX_CALL_MARKERS + 1)
    out, choice, calls = run(content)
    assert calls == [] and out.status == "unparsed" and choice["message"]["content"] == content
    assert any(f"more than {MAX_CALL_MARKERS}" in n for n in out.notes)


def test_huge_numbers_never_crash_or_become_infinity():
    big = "1" * 5000
    for content in (
        '{"name": "read_file", "arguments": {"path": "a", "start_line": ' + big + "}}",
        '<tool_call>{"name": "read_file", "arguments": {"path": "a", "start_line": ' + big + "}}</tool_call>",
        '<tool_call>{"name": "read_file", "arguments": {"path": "a", "start_line": 1e999}}</tool_call>',
    ):
        _, choice, calls = run(content)
        assert calls == [] and choice["message"]["content"] == content
    with pytest.raises(JSONRepairError):
        loads('{"a": 1e999}')
    with pytest.raises(JSONRepairError):
        loads('{"a": ' + big + "}")
    # an integer parameter written with 5000 digits stays text (not a crash)
    xml = (
        "<tool_call>\n<function=read_file>\n<parameter=path>\na\n</parameter>\n<parameter=start_line>\n"
        + big
        + "\n</parameter>\n</function>\n</tool_call>"
    )
    assert run(xml)[2] == [("read_file", {"path": "a", "start_line": big})]
    assert coerce({"n": big}, {"type": "object", "properties": {"n": {"type": "integer"}}})[0] == {"n": big}


# -- L1: a call on the same line as the end of reasoning ------------------------

GEMMA_DOC_TOOL = schema_tool(
    "get_current_temperature", {"type": "object", "properties": {"location": {"type": "string"}}}
)


def test_l1_google_documented_gemma4_thinking_and_call():
    # https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4 ("reasoning
    # and function calling"): no newline between <channel|> and <|tool_call>
    content = (
        "<|channel>thought\nThe user wants the temperature in London.\n<channel|>"
        '<|tool_call>call:get_current_temperature{location:<|"|>London<|"|>}<tool_call|><|tool_response>'
    )
    out, choice, calls = run(content, tools=[GEMMA_DOC_TOOL])
    assert calls == [("get_current_temperature", {"location": "London"})]
    assert out.formats == ["gemma"] and choice["message"]["content"] is None


SAME_LINE = {
    "a1-gemma": (
        '<|channel>thought\nThe user wants the weather in London.\n<channel|><|tool_call>call:read_file{path:<|"|>src/router.ts<|"|>}<tool_call|><|tool_response>',
        "gemma",
        {"path": "src/router.ts"},
    ),
    "a2-qwen-xml": (
        "<think>\nRead it first.\n</think><tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>",
        "qwen3_coder_xml",
        {"path": "a.py"},
    ),
    "deepseek": (
        "<think>\nNeed the file.\n</think>"
        + DS
        + 'read_file<｜tool▁sep｜>{"path": "a.py"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
        "deepseek",
        {"path": "a.py"},
    ),
    "hermes": (
        '<think>\nNeed the file.\n</think><tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>',
        "hermes",
        {"path": "a.py"},
    ),
    "a3-magistral": (
        '[THINK]Need the file first.[/THINK][TOOL_CALLS]read_file[ARGS]{"path": "main.rs"}',
        "mistral",
        {"path": "main.rs"},
    ),
    "harmony": (
        "<|channel|>analysis<|message|>Need the file.<|end|><|start|>assistant<|channel|>commentary "
        'to=functions.read_file <|constrain|>json<|message|>{"path": "a.py"}<|call|>',
        "harmony",
        {"path": "a.py"},
    ),
}


@pytest.mark.parametrize("name", sorted(SAME_LINE))
def test_l1_call_right_after_reasoning_on_the_same_line(name):
    content, fmt, args = SAME_LINE[name]
    out, choice, calls = run(content)
    assert calls == [("read_file", args)]
    assert out.formats == [fmt]
    assert choice["message"]["content"] is None
    # nothing but the reasoning block and the call markup was removed
    assert out.removed[0] == [(0, len(content))]


def test_l1_example_after_reasoning_mid_sentence_is_still_text():
    content = (
        '<think>\nx\n</think>Qwen writes <tool_call>\n{"name": "read_file", "arguments": {"path": "a"}}\n</tool_call>'
    )
    assert run(content)[2] == []


# -- L2: Magistral [THINK]...[/THINK] -------------------------------------------


def test_l2_magistral_think_is_leading_reasoning():
    out, choice, calls = run("[THINK]The user only wants an explanation.[/THINK]The cache key ignores the locale.")
    assert calls == [] and out.status == "think-stripped"
    assert choice["message"]["content"] == "The cache key ignores the locale."
    out, choice, _ = run("[THINK]x[/THINK]answer", opts=Options(strip_think=False))
    assert out.status == "unchanged" and choice["message"]["content"] == "[THINK]x[/THINK]answer"
    # [THINK] that does not start the reply is text
    out, choice, _ = run("Use the [THINK] token to open reasoning; [/THINK] closes it.")
    assert out.status == "unchanged"


# -- L4: the README's list of shapes that convert is exact ----------------------

EXAMPLE = '<tool_call>\n{"name": "run_command", "arguments": {"command": "make clean"}}\n</tool_call>'
DOCUMENTED_FALSE_POSITIVES = {
    "after like this:": "Call it like this:\n" + EXAMPLE,
    "numbered list item": "1. " + EXAMPLE,
    "line after a heading": "## Example\n" + EXAMPLE,
    "list continuation line": "- Example:\n  " + EXAMPLE.replace("\n", "\n  "),
    "lazy block-quote line": "> Example:\n" + EXAMPLE,
    "footnote": "[^1]: " + EXAMPLE,
    "after a full-width colon": "例：" + EXAMPLE,
    "whole-reply JSON": '{"name": "run_command", "arguments": {"command": "make clean"}}',
    "whole-reply json fence": '```json\n{"name": "run_command", "arguments": {"command": "make clean"}}\n```',
}
NOT_CONVERTED = {
    "bullet item": "- " + EXAMPLE,
    "mid-sentence": "Qwen writes " + EXAMPLE,
    "followed by prose": EXAMPLE + "\nThat is the format.",
    "indented 4 columns": "Example:\n\n    " + EXAMPLE.replace("\n", "\n    "),
}


@pytest.mark.parametrize("name", sorted(DOCUMENTED_FALSE_POSITIVES))
def test_l4_documented_false_positive_shapes_convert(name):
    # README Limits lists exactly these shapes; if one stops converting, update it
    assert run(DOCUMENTED_FALSE_POSITIVES[name])[2] == [("run_command", {"command": "make clean"})]


@pytest.mark.parametrize("name", sorted(NOT_CONVERTED))
def test_l4_shapes_the_rules_leave_alone(name):
    assert run(NOT_CONVERTED[name])[2] == []


# -- a fence with more than a language in its info string is a file shown -------


def test_json_fence_with_a_title_is_an_example_not_a_call():
    # reviewer 4 corpus E33
    content = '```json title=example.json\n{"name": "run_command", "arguments": {"command": "make clean"}}\n```'
    _, choice, calls = run(content)
    assert calls == [] and choice["message"]["content"] == content


# -- M1: other requests stay responsive while a large repair runs ---------------


def test_offload_runs_small_replies_in_a_thread_and_large_ones_in_a_process():
    import asyncio

    from toolfix.worker import Offload, ReplyJob

    request = {"model": "m", "messages": [], "tools": TOOLS}
    body = {
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": COMPLETE["hermes"]}, "finish_reason": "stop"}
        ]
    }
    raw = json.dumps(body).encode()

    async def go(offload):
        try:
            small = await offload.run(ReplyJob(request, raw, False, Options()))
            big = await offload.run(ReplyJob(request, raw + b" " * 2048, False, Options()))
            return small, big
        finally:
            await offload.aclose()

    small, big = asyncio.run(go(Offload(threshold=1024)))
    assert small.worker_pid == os.getpid() and big.worker_pid != os.getpid()
    for r in (small, big):
        assert r.parsed and r.outcome.status == "repaired"
        assert json.loads(r.body)["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "read_file"
    # negative threshold: never a process
    small, big = asyncio.run(go(Offload(threshold=-1)))
    assert big.worker_pid == os.getpid()


def test_offload_survives_a_dead_worker():
    import asyncio
    import signal

    from toolfix.worker import Offload, ReplyJob

    request = {"model": "m", "messages": [], "tools": TOOLS}
    raw = json.dumps({"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}]}).encode()

    lines: list[str] = []

    async def go():
        offload = Offload(threshold=0, workers=1, log=lines.append)
        try:
            first = await offload.run(ReplyJob(request, raw, False, Options()))
            assert first.worker_pid != os.getpid()  # never kill the test run itself
            os.kill(first.worker_pid, signal.SIGKILL)
            await asyncio.sleep(0.5)
            second = await offload.run(ReplyJob(request, raw, False, Options()))  # pool broken: thread
            third = await offload.run(ReplyJob(request, raw, False, Options()))  # a fresh pool
            return first, second, third
        finally:
            await offload.aclose()

    first, second, third = asyncio.run(go())
    assert first.worker_pid != os.getpid()
    assert lines == [f"worker process {first.worker_pid} stopped during a job; doing that job in a thread"] or not lines
    assert second.parsed and third.parsed
    assert third.worker_pid not in (os.getpid(), first.worker_pid)


def test_non_json_upstream_body_is_reported_by_the_worker():
    from toolfix.worker import ReplyJob, process_reply

    assert process_reply(ReplyJob({"tools": TOOLS}, b"<html>oops", False, Options())).parsed is False


def test_readme_says_what_the_proxy_does_with_large_replies():
    with open(os.path.join(os.path.dirname(__file__), "..", "README.md"), encoding="utf-8") as f:
        readme = f.read()
    assert "worker process" in readme
    assert not re.search(r"Parsing runs in a worker thread, so a large reply does not hold up", readme)


def test_other_requests_stay_under_300ms_while_a_large_repair_runs(fake):
    """The real `toolfix serve`: while a 12 MB write is decoded, repaired and
    re-encoded, /toolfix/stats and a pass-through request stay fast (review 4
    M1: a 60 KB reply stalled every request for 11 s)."""
    import http.client
    import shutil
    import signal
    import subprocess
    import sys
    import threading

    from conftest import free_port

    bin_ = shutil.which("toolfix", path=os.path.dirname(sys.executable)) or shutil.which("toolfix")
    port = free_port()
    proc = subprocess.Popen(
        [bin_, "serve", "--upstream", fake.url, "--port", str(port), "--quiet"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )

    def get(path):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            t = time.perf_counter()
            conn.request("GET", path)
            resp = conn.getresponse()
            resp.read()
            return resp.status, time.perf_counter() - t
        finally:
            conn.close()

    def post(model):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps({"model": model, "messages": [], "tools": TOOLS}))
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    try:
        for _ in range(100):
            try:
                get("/toolfix/stats")
                break
            except OSError:
                time.sleep(0.1)
        # warm-up: the worker processes import toolfix once
        assert post("big-write-1")[0] == 200
        # The best of up to three runs: a stalled event loop fails every run,
        # while a machine shared with other work can delay any one request.
        worst: list[float] = []
        for _ in range(3):
            result: dict = {}
            big = threading.Thread(target=lambda result=result: result.update(r=post("big-write-12")))
            latencies = []
            big.start()
            while big.is_alive():
                for path in ("/toolfix/stats", "/v1/models"):
                    status, seconds = get(path)
                    assert status == 200
                    latencies.append(seconds)
                time.sleep(0.02)
            big.join()
            status, body = result["r"]
            assert status == 200
            reply = json.loads(body)
            args = json.loads(reply["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            assert len(args["content"]) == 12_000_000
            assert len(latencies) >= 6, "the large repair finished too quickly to measure anything"
            worst.append(max(latencies))
            if max(latencies) < 0.3:
                break
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/toolfix/stats")
        stats = json.loads(conn.getresponse().read())
        conn.close()
        assert stats["offloaded"] == 1 + len(worst)  # every large reply was handled in a worker process
        assert min(worst) < 0.3, f"max latency per run: {[round(w * 1000) for w in worst]} ms"
    finally:
        proc.send_signal(signal.SIGINT)
        _, err = proc.communicate(timeout=30)
    assert proc.returncode == 0 and "Traceback" not in err
