from __future__ import annotations

import copy
import json
import re

import pytest

from helpers import TOOLS, calls_of, request, response
from toolfix.repair import Options, is_tool_request, make_call_id, repair_response

XML = (
    "<think>\nI need the test file.\n</think>\nReading the test.\n<tool_call>\n<function=read_file>\n"
    "<parameter=path>\ntests/t.py\n</parameter>\n<parameter=max_lines>\n40\n</parameter>\n</function>\n</tool_call>"
)


def test_repairs_text_call_into_tool_calls():
    resp = response(XML)
    original = copy.deepcopy(resp)
    out = repair_response(request(), resp)
    assert out.status == "repaired" and out.formats == ["qwen3_coder_xml"] and out.calls == 1
    choice = out.response["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] == "Reading the test."
    tc = choice["message"]["tool_calls"][0]
    assert re.fullmatch(r"call_[A-Za-z0-9]{24}", tc["id"])
    assert tc["type"] == "function"
    assert isinstance(tc["function"]["arguments"], str)
    assert calls_of(out.response) == [("read_file", {"path": "tests/t.py", "max_lines": 40})]
    assert resp == original  # input not mutated
    assert out.header() == "repaired"


def test_content_becomes_null_when_only_a_call():
    out = repair_response(
        request(), response('<tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call>')
    )
    assert out.response["choices"][0]["message"]["content"] is None


def test_schema_coercion_on_recovered_calls():
    out = repair_response(
        request(),
        response('<tool_call>{"name": "read_file", "arguments": {"path": "a", "max_lines": "12"}}</tool_call>'),
    )
    assert calls_of(out.response) == [("read_file", {"path": "a", "max_lines": 12})]
    assert any("coerced" in n for n in out.notes)


def test_schema_problems_reported_and_strict_mode():
    text = '<tool_call>{"name": "write_file", "arguments": {"path": "a"}}</tool_call>'
    out = repair_response(request(), response(text))
    assert out.status == "repaired"
    assert "schema: write_file: arguments: missing required key 'content'" in out.notes
    strict = repair_response(request(), response(text), Options(strict_schema=True))
    assert strict.status == "unparsed"
    assert strict.response["choices"][0]["message"]["content"] == text


def test_unparsed_leaves_response_identical():
    resp = response('<tool_call>{"name": "read_file", "arguments": {"path": </tool_call>')
    out = repair_response(request(), resp)
    assert out.status == "unparsed" and out.header() == "unparsed"
    assert out.response is resp
    assert out.empty is False


def test_unknown_tool_leaves_response_identical():
    resp = response('<tool_call>{"name": "format_disk", "arguments": {}}</tool_call>')
    out = repair_response(request(), resp)
    assert out.status == "unparsed" and out.response is resp
    assert any("format_disk" in n for n in out.notes)


def test_tool_free_requests_are_skipped():
    resp = response('<tool_call>{"name": "read_file", "arguments": {}}</tool_call>')
    body = {"model": "m", "messages": []}
    out = repair_response(body, resp)
    assert out.status == "skipped" and out.response is resp
    assert repair_response(request(tool_choice="none"), resp).status == "skipped"
    assert repair_response(None, resp).status == "skipped"
    assert repair_response(request(), "not a dict").status == "skipped"
    assert repair_response(request(), {"object": "error"}).status == "skipped"


def test_is_tool_request():
    assert is_tool_request(request())
    assert is_tool_request(request(tool_choice="auto"))
    assert not is_tool_request(request(tool_choice="none"))
    assert not is_tool_request({"tools": []})
    assert is_tool_request({"functions": [{"name": "f"}]})
    assert not is_tool_request("x")


def test_plain_answer_unchanged():
    resp = response("The answer is 4.")
    out = repair_response(request(), resp)
    assert out.status == "unchanged" and out.response is resp and not out.empty and out.header() == "unchanged"
    assert repair_response({}, resp).header() is None


def test_think_stripping_default_and_disabled():
    resp = response("<think>hmm</think>\nThe answer is 4.")
    out = repair_response(request(), resp)
    assert out.status == "think-stripped"
    assert out.response["choices"][0]["message"]["content"] == "The answer is 4."
    kept = repair_response(request(), resp, Options(strip_think=False))
    assert kept.status == "unchanged"


def test_think_kept_but_call_removed_when_strip_disabled():
    out = repair_response(request(), response(XML), Options(strip_think=False))
    content = out.response["choices"][0]["message"]["content"]
    assert content.startswith("<think>") and "<tool_call>" not in content and "Reading the test." in content


def test_call_inside_think_is_not_taken_when_there_is_an_answer():
    text = (
        '<think>maybe <tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call></think>No call needed.'
    )
    out = repair_response(request(), response(text))
    assert out.status == "think-stripped"
    assert "tool_calls" not in out.response["choices"][0]["message"]


def test_call_inside_think_with_nothing_else_is_recovered():
    # vllm-project/vllm#39056
    text = '<think>\nI need it.\n<tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call>\n</think>'
    out = repair_response(request(), response(text))
    assert out.status == "repaired" and out.formats == ["hermes@reasoning"]
    assert out.response["choices"][0]["message"]["content"] is None
    # bare JSON inside reasoning is not trusted
    text = '<think>{"name": "read_file", "parameters": {"path": "a"}}</think>'
    assert repair_response(request(), response(text)).status != "repaired"


def test_call_in_reasoning_field_is_recovered():
    reasoning = (
        "Open it.\n<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
    )
    out = repair_response(request(), response("", reasoning_content=reasoning))
    assert out.status == "repaired"
    msg = out.response["choices"][0]["message"]
    assert msg["reasoning_content"] == "Open it."
    assert calls_of(out.response) == [("read_file", {"path": "a.py"})]
    out = repair_response(request(), response(None, reasoning=reasoning))
    assert out.status == "repaired" and out.response["choices"][0]["message"]["reasoning"] == "Open it."


def test_empty_detection():
    assert repair_response(request(), response("")).empty
    assert repair_response(request(), response(None)).empty
    assert repair_response(request(), response("   \n")).empty
    assert repair_response(request(), response("<think>only thoughts</think>")).empty
    assert repair_response(request(), response(None, tool_calls=[])).empty
    assert repair_response(request(), response("", finish_reason="length")).empty
    assert repair_response(request(), {"choices": []}).empty
    assert not repair_response(request(), response("hi")).empty


def test_native_tool_calls_untouched_when_fine():
    native = [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a"}'}}]
    resp = response(None, finish_reason="tool_calls", tool_calls=native)
    out = repair_response(request(), resp)
    assert out.status == "unchanged" and out.response is resp and out.calls == 1


def test_native_tool_calls_normalised():
    native = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "Read_File", "arguments": {"path": "a", "max_lines": "3"}},
        },
        {"function": {"name": "run_command", "arguments": "{'command': 'ls',}"}},
        {"id": "c3", "type": "function", "function": {"name": "list-files", "arguments": ""}},
        {"id": "c4", "type": "function", "function": {"name": "read_file", "arguments": json.dumps('{"path": "b"}')}},
    ]
    out = repair_response(request(), response("<think>x</think>", finish_reason="stop", tool_calls=native))
    assert out.status == "normalised"
    msg = out.response["choices"][0]["message"]
    assert out.response["choices"][0]["finish_reason"] == "tool_calls"
    assert msg["content"] is None
    assert calls_of(out.response) == [
        ("read_file", {"path": "a", "max_lines": 3}),
        ("run_command", {"command": "ls"}),
        ("list-files", {}),
        ("read_file", {"path": "b"}),
    ]
    assert msg["tool_calls"][1]["id"].startswith("call_") and msg["tool_calls"][1]["type"] == "function"


def test_native_unrepairable_arguments():
    native = [{"id": "c", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a'}}]
    resp = response(None, finish_reason="tool_calls", tool_calls=native)
    out = repair_response(request(), resp)
    assert out.status == "unparsed" and out.response is resp


def test_native_finish_reason_fixed():
    native = [{"id": "c", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a"}'}}]
    out = repair_response(request(), response(None, finish_reason="stop", tool_calls=native))
    assert out.status == "normalised" and out.response["choices"][0]["finish_reason"] == "tool_calls"


def test_legacy_function_call():
    body = {"model": "m", "messages": [], "functions": [t["function"] for t in TOOLS]}
    out = repair_response(body, response('{"name": "read_file", "arguments": {"path": "a"}}'))
    assert out.status == "repaired"
    choice = out.response["choices"][0]
    assert choice["finish_reason"] == "function_call"
    assert choice["message"]["function_call"] == {"name": "read_file", "arguments": '{"path": "a"}'}
    assert "tool_calls" not in choice["message"]
    two = '[{"name": "read_file", "arguments": {"path": "a"}}, {"name": "read_file", "arguments": {"path": "b"}}]'
    assert repair_response(body, response(two)).status == "unparsed"
    native = response(None, function_call={"name": "read_file", "arguments": {"path": "a"}})
    out = repair_response(body, native)
    assert out.status == "normalised"
    assert out.response["choices"][0]["message"]["function_call"]["arguments"] == '{"path": "a"}'


def test_finish_reason_length_refuses_truncated_json():
    text = '<tool_call>{"name": "read_file", "arguments": {"path": "a"}'
    assert repair_response(request(), response(text, finish_reason="length")).status == "unparsed"
    # no </tool_call> and unbalanced: cut off, even with "stop" (review 4 H1)
    assert repair_response(request(), response(text, finish_reason="stop")).status == "unparsed"
    closed = text + "</tool_call>"
    assert repair_response(request(), response(closed, finish_reason="stop")).status == "repaired"
    assert repair_response(request(), response(closed, finish_reason="length")).status == "unparsed"


def test_multiple_choices():
    resp = response('<tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call>')
    resp["choices"].append({"index": 1, "message": {"role": "assistant", "content": "plain"}, "finish_reason": "stop"})
    out = repair_response(request(), resp)
    assert out.status == "repaired"
    assert out.response["choices"][1]["message"]["content"] == "plain"


def test_mistral_ids_are_nine_chars():
    out = repair_response(request(), response('[TOOL_CALLS]read_file[ARGS]{"path": "a"}'))
    assert re.fullmatch(r"[A-Za-z0-9]{9}", out.response["choices"][0]["message"]["tool_calls"][0]["id"])
    assert len(make_call_id()) == 29


def test_harmony_cleanup_in_content():
    text = (
        "<|channel|>analysis<|message|>Need file.<|end|><|start|>assistant<|channel|>commentary "
        'to=functions.read_file <|constrain|>json<|message|>{"path": "a"}<|call|>'
    )
    out = repair_response(request(), response(text))
    assert out.status == "repaired"
    assert out.response["choices"][0]["message"]["content"] is None


def test_non_string_content_is_ignored():
    resp = response([{"type": "text", "text": "hi"}])
    assert repair_response(request(), resp).status == "unchanged"


def test_message_not_a_dict():
    resp = {"choices": [{"index": 0, "message": "oops"}]}
    assert repair_response(request(), resp).status == "unchanged"


# -- review round 1 regressions ------------------------------------------------


def test_think_text_inside_tool_arguments_round_trips():
    # review H1: think-stripping must never touch tool-call arguments
    xml = (
        "<tool_call>\n<function=write_file>\n<parameter=path>\nstrip.py\n</parameter>\n<parameter=content>\n"
        "def strip(t):\n    return t.split('</think>')[-1]\n</parameter>\n</function>\n</tool_call>"
    )
    out = repair_response(request(), response(xml))
    assert calls_of(out.response) == [
        ("write_file", {"path": "strip.py", "content": "def strip(t):\n    return t.split('</think>')[-1]"})
    ]
    hermes = '<tool_call>\n{"name": "write_file", "arguments": {"path": "s.py", "content": "x = t.split(\'</think>\')[-1]\\n"}}\n</tool_call>'
    out = repair_response(request(), response(hermes))
    assert calls_of(out.response) == [("write_file", {"path": "s.py", "content": "x = t.split('</think>')[-1]\n"})]


def test_think_text_in_code_is_content():
    for text in (
        "Qwen3 wraps reasoning in `<think>` and `</think>` tags.",
        'Use this:\n```python\nanswer = text.split("</think>")[-1]\n```\nDone.',
    ):
        resp = response(text)
        out = repair_response(request(), resp)
        assert out.status == "unchanged" and out.response is resp


def test_rm_rf_example_is_not_executed():
    # review H2
    text = (
        "If you want the agent to clean the build folder, it would send this call:\n\n"
        '```json\n{"name": "run_command", "arguments": {"command": "rm -rf build/"}}\n```'
    )
    out = repair_response(request(), response(text))
    assert out.status == "unchanged"


# -- review round 2 regressions ------------------------------------------------


def test_think_text_in_bare_json_and_pythonic_arguments():
    # review 2 H1: parse calls on the raw content before deciding about reasoning
    for mode in ("leading", "lone-close"):
        bare = '{"name": "write_file", "parameters": {"path": "s.py", "content": "ans = out.split(\\"</think>\\")[-1]\\n"}}'
        out = repair_response(request(), response(bare), Options(reasoning=mode))
        assert calls_of(out.response) == [
            ("write_file", {"path": "s.py", "content": 'ans = out.split("</think>")[-1]\n'})
        ]
        py = "[write_file(path='s.py', content='ans = out.split(\"</think>\")[-1]\\n')]"
        out = repair_response(request(), response(py), Options(reasoning=mode))
        assert calls_of(out.response) == [
            ("write_file", {"path": "s.py", "content": 'ans = out.split("</think>")[-1]\n'})
        ]
    out = repair_response(request(), response(bare), Options(strip_think=False))
    assert out.status == "repaired"


def test_lone_close_think_in_prose_is_kept_by_default():
    # review 2 M1
    text = "The reasoning ends at the </think> tag, so everything after it is the answer shown to the user."
    resp = response(text)
    out = repair_response(request(), resp)
    assert out.status == "unchanged" and out.response is resp
    out = repair_response(
        request(), response("Reasoning here.</think>\n\nThe answer."), Options(reasoning="lone-close")
    )
    assert out.status == "think-stripped" and out.response["choices"][0]["message"]["content"] == "The answer."
    # lone-close mode with a call after the reasoning
    text = 'Need the file.</think>\n<tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call>'
    out = repair_response(request(), response(text), Options(reasoning="lone-close"))
    assert calls_of(out.response) == [("read_file", {"path": "a"})]
    assert out.response["choices"][0]["message"]["content"] is None


def test_end_of_turn_tokens_are_removed_from_remaining_content():
    # review 2 L1
    text = 'The fix is in. Running the tests:\n<tool_call>{"name": "run_command", "arguments": {"command": "pytest"}}</tool_call><|im_end|>'
    out = repair_response(request(), response(text))
    assert out.response["choices"][0]["message"]["content"] == "The fix is in. Running the tests:"
    for tok in ("<|eom_id|>", "<|eot_id|>"):
        out = repair_response(request(), response('<function=read_file>{"path": "go.mod"}</function>' + tok))
        assert out.status == "repaired" and out.response["choices"][0]["message"]["content"] is None


def test_crlf_prose_keeps_its_line_endings():
    text = "Line one.\r\nLine two.\r\n<tool_call>\r\n<function=run_command>\r\n<parameter=command>\r\ndir\r\n</parameter>\r\n</function>\r\n</tool_call>"
    out = repair_response(request(), response(text))
    assert out.response["choices"][0]["message"]["content"] == "Line one.\r\nLine two."
    assert calls_of(out.response) == [("run_command", {"command": "dir"})]


def test_raw_first_parse_beats_a_think_close_inside_arguments():
    # review 2 H1 design: calls are parsed on the raw content before reasoning
    # is decided, so a </think> inside arguments never ends a reasoning block
    text = (
        "<think>\nI'll save the helper.\n"
        '<tool_call>{"name": "write_file", "arguments": {"path": "s.py", "content": "a.split(\'</think>\')"}}</tool_call>'
    )
    out = repair_response(request(), response(text))
    assert calls_of(out.response) == [("write_file", {"path": "s.py", "content": "a.split('</think>')"})]


# -- review round 3 regressions ------------------------------------------------


@pytest.mark.parametrize(
    ("after_think"),
    [
        "```python\nimport os\n\n\ndef main():\n    return os.getcwd()\n```",  # PEP 8 blank lines
        "```diff\n--- a/x.py\n+++ b/x.py\n@@ -1,3 +1,3 @@\n a = 1\n \n-b = 2\n+b = 3\n```",  # diff context line " "
        "Roses are red,  \nviolets are blue.",  # Markdown hard line break
        "Section A\x0cSection B Line sep",  # form feed, U+2028
        "  - indented bullet stays indented\n  - second",  # leading indentation
        "trailing spaces stay   \n\n\n\nand blank lines too\n\n",
    ],
)
def test_think_stripping_removes_only_the_block(after_think):
    # review 3 N1: the rest of the reply is byte-identical
    out = repair_response(request(), response("<think>\nreasoning\n</think>\n\n" + after_think))
    assert out.response["choices"][0]["message"]["content"] == after_think
    assert out.removed == {0: [(0, len("<think>\nreasoning\n</think>\n\n"))]}


def test_prose_next_to_a_call_is_byte_identical():
    # review 3 N2: tokens in inline code and code blocks in the prose are kept
    prose = (
        "I'll make the parser drop `<|im_end|>` and `</s>` tokens.\n\n```python\nimport os\n\n\nx = 1\n```\n\n"
        "Writing it now."
    )
    text = (
        prose
        + '\n<tool_call>\n{"name": "write_file", "arguments": {"path": "c.py", "content": "x = 1\\n"}}\n</tool_call><|im_end|>'
    )
    out = repair_response(request(), response(text))
    assert out.response["choices"][0]["message"]["content"] == prose
    assert out.removed == {0: [(len(prose), len(text))]}
    assert calls_of(out.response) == [("write_file", {"path": "c.py", "content": "x = 1\n"})]


def test_lone_surrogates_do_not_break_serialisation():
    # review 3 L1 (library side): repair works; the proxy serialises safely
    from toolfix.proxy import dump_json
    from toolfix.sse import completion_to_chunks, encode_events

    text = '<tool_call>{"name": "write_file", "arguments": {"path": "s.txt", "content": "\\ud83d half"}}</tool_call>'
    out = repair_response(request(), response(text))
    body = dump_json(out.response)
    assert json.loads(body)["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "write_file"
    encode_events(completion_to_chunks(out.response))  # must not raise


def test_whitespace_around_prose_is_kept():
    # minimal edit: leading indentation and blank lines before the prose stay
    prose = "\n\n  Indented note.\n\n    code-ish line\n\nReading it."
    text = prose + '\n<tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call>\n'
    out = repair_response(request(), response(text))
    assert out.response["choices"][0]["message"]["content"] == prose
