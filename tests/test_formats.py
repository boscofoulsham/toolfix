"""Per-format parser tests: true positives, malformed input and false positives."""

from __future__ import annotations

import pytest

from helpers import TOOLS
from toolfix.formats import Context, extract, find_fences, find_think_regions
from toolfix.schema import ToolIndex, tools_from_request


def ctx(allow_truncated: bool = True) -> Context:
    return Context(ToolIndex(tools_from_request({"tools": TOOLS})[0]), allow_truncated=allow_truncated)


def run(text: str, **kw):
    ex = extract(text, ctx(**kw))
    return ex, [(c.name, c.arguments) for c in ex.calls]


def remaining(text: str, ex) -> str:
    out = text
    for c in sorted(ex.calls, key=lambda c: c.start, reverse=True):
        out = out[: c.start] + out[c.end :]
    return out.strip()


# -- 1. Hermes / Qwen2.5 / Qwen3 <tool_call>{json}</tool_call> ----------------


def test_hermes_single():
    text = '<tool_call>\n{"name": "read_file", "arguments": {"path": "src/app.py"}}\n</tool_call>'
    ex, calls = run(text)
    assert calls == [("read_file", {"path": "src/app.py"})]
    assert ex.formats == ["hermes"]
    assert remaining(text, ex) == ""


def test_hermes_multiple_with_prose_and_nested_unicode():
    text = (
        "Let me look at both files.\n"
        '<tool_call>\n{"name": "read_file", "arguments": {"path": "docs/naïve-日本.md"}}\n</tool_call>\n'
        '<tool_call>\n{"name": "run_command", "arguments": {"command": "ls", "env": {"A": {"B": [1, 2]}}}}\n'
        "</tool_call>"
    )
    ex, calls = run(text)
    assert calls == [
        ("read_file", {"path": "docs/naïve-日本.md"}),
        ("run_command", {"command": "ls", "env": {"A": {"B": [1, 2]}}}),
    ]
    assert remaining(text, ex) == "Let me look at both files."


def test_hermes_repairs_and_aliases():
    text = "<tool_call>{'name': 'Read-File', 'parameters': {'path': 'a.py', 'max_lines': '5',},}</tool_call>"
    ex, calls = run(text)
    assert calls == [("read_file", {"path": "a.py", "max_lines": "5"})]  # coercion happens later in repair
    assert "single-quoted string" in ex.calls[0].repairs


def test_hermes_arguments_as_json_string_and_missing_close_tag():
    text = '<tool_call>{"name": "read_file", "arguments": "{\\"path\\": \\"a.py\\"}"}'
    _, calls = run(text)
    assert calls == [("read_file", {"path": "a.py"})]


def test_hermes_two_objects_in_one_block_and_fenced_body():
    text = '<tool_call>\n```json\n{"name": "read_file", "arguments": {"path": "a"}}\n```\n</tool_call>'
    assert run(text)[1] == [("read_file", {"path": "a"})]
    text = '<tool_call>\n{"name": "read_file", "arguments": {"path": "a"}}\n{"name": "read_file", "arguments": {"path": "b"}}\n</tool_call>'
    assert [a["path"] for _, a in run(text)[1]] == ["a", "b"]


def test_hermes_no_arguments_key_means_empty_object():
    assert run('<tool_call>{"name": "list_files"}</tool_call>')[1] == [("list-files", {})]


@pytest.mark.parametrize(
    "text, reason",
    [
        ('<tool_call>{"name": "read_file", "arguments": {"path": </tool_call>', "not valid JSON"),
        ('<tool_call>{"name": "rm_rf", "arguments": {}}</tool_call>', "not defined"),
        ('<tool_call>{"arguments": {}}</tool_call>', "no 'name'"),
        ('<tool_call>{"name": "read_file", "arguments": [1]}</tool_call>', "must be a JSON object"),
        ('<tool_call>{"name": "read_file", "arguments": "not json"}</tool_call>', "not valid JSON"),
    ],
)
def test_hermes_malformed_is_reported_not_guessed(text, reason):
    ex, calls = run(text)
    assert calls == []
    assert ex.failures and reason in ex.failures[0].reason


def test_empty_or_prose_tool_call_block_is_neither_call_nor_failure():
    assert not run("<tool_call>  </tool_call>")[0]
    assert not run("<tool_call>I will call read_file now</tool_call>")[0]
    assert not run("Wrap each call in <tool_call> and </tool_call> tags.")[0]


def test_closing_tag_inside_an_argument_string():
    text = (
        'Writing docs.\n<tool_call>{"name": "write_file", "arguments": {"path": "d.md", '
        '"content": "Calls end with </tool_call> in Hermes."}}</tool_call>'
    )
    ex, calls = run(text)
    assert calls == [("write_file", {"path": "d.md", "content": "Calls end with </tool_call> in Hermes."})]
    assert remaining(text, ex) == "Writing docs."
    # prose after the call: it is part of an explanation, not converted
    assert run(text + "\nDone.")[1] == []
    # a closing tag in the string with junk (not a closing tag) after the JSON stays a failure
    assert run('<tool_call>{"name": "write_file", "arguments": {"content": "a </tool_call> b"}} trailing')[0].failures


def test_unclosed_tool_call_followed_by_prose_is_not_converted():
    text = '<tool_call>{"name": "read_file", "arguments": {"path": "a"}}\nI will wait for the result.'
    _, calls = run(text)
    assert calls == []


def test_nan_is_not_json():
    ex, _ = run('<tool_call>{"name": "run_command", "arguments": {"command": "x", "ratio": NaN}}</tool_call>')
    assert ex.failures


def test_backticks_inside_call_arguments_do_not_hide_it():
    text = '<tool_call>{"name": "run_command", "arguments": {"command": "echo `date` > out.txt"}}</tool_call>'
    assert run(text)[1] == [("run_command", {"command": "echo `date` > out.txt"})]
    text = 'Run `this` first.\n<tool_call>{"name": "run_command", "arguments": {"command": "ls"}}</tool_call>'
    assert run(text)[1] == [("run_command", {"command": "ls"})]


def test_hermes_truncated_with_finish_length_is_refused():
    # A missing final brace is closed only when </tool_call> shows the call
    # was finished (review 4 H1); a call that simply stops is never completed.
    closed = '<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}</tool_call>'
    assert run(closed)[1] == [("read_file", {"path": "a.py"})]
    ex, calls = run(closed, allow_truncated=False)
    assert calls == [] and ex.failures
    ex, calls = run('<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}')
    assert calls == [] and ex.failures


# -- 2. Qwen3-Coder XML --------------------------------------------------------


def test_qwen3_coder_xml_types_and_multiline():
    text = (
        "Writing the file now.\n<tool_call>\n<function=write_file>\n<parameter=path>\nsrc/a.py\n</parameter>\n"
        "<parameter=content>\ndef f():\n    return 1\n\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=run_command>\n<parameter=command>\npytest -q\n</parameter>\n"
        "<parameter=timeout_seconds>\n60\n</parameter>\n<parameter=verbose>\nTrue\n</parameter>\n"
        "<parameter=ratio>\n0.25\n</parameter>\n<parameter=env>\n{'CI': '1'}\n</parameter>\n"
        '<parameter=args>\n["-x"]\n</parameter>\n</function>\n</tool_call>'
    )
    ex, calls = run(text)
    assert calls == [
        ("write_file", {"path": "src/a.py", "content": "def f():\n    return 1\n"}),
        (
            "run_command",
            {
                "command": "pytest -q",
                "timeout_seconds": 60,
                "verbose": True,
                "ratio": 0.25,
                "env": {"CI": "1"},
                "args": ["-x"],
            },
        ),
    ]
    assert ex.formats == ["qwen3_coder_xml"]
    assert remaining(text, ex) == "Writing the file now."


def test_qwen3_coder_xml_unknown_param_and_bad_values_stay_text():
    text = (
        "<tool_call><function=run_command><parameter=command>ls</parameter>"
        "<parameter=timeout_seconds>soon</parameter>"
        "<parameter=ratio>inf</parameter></function></tool_call>"
    )
    assert run(text)[1] == [("run_command", {"command": "ls", "timeout_seconds": "soon", "ratio": "inf"})]


def test_qwen3_coder_xml_undeclared_parameter():
    # review 3 N6: a parameter the tool does not declare is refused...
    text = "<tool_call><function=run_command><parameter=command>ls</parameter><parameter=extra>7</parameter></function></tool_call>"
    ex, calls = run(text)
    assert calls == [] and "not in the tool's schema" in ex.failures[0].reason
    # ...unless the schema allows extra properties
    open_tool = {
        "name": "run_command",
        "parameters": {"type": "object", "properties": {"command": {}}, "additionalProperties": True},
    }
    ex = extract(text, Context(ToolIndex([open_tool])))
    assert [(c.name, c.arguments) for c in ex.calls] == [("run_command", {"command": "ls", "extra": "7"})]


def test_qwen3_coder_xml_missing_opening_tag():
    # QwenLM/Qwen3-Coder#475: the model drops the opening <tool_call>
    text = "Saving.\n<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>"
    ex, calls = run(text)
    assert calls == [("read_file", {"path": "README.md"})]
    assert remaining(text, ex) == "Saving."


def test_qwen3_coder_xml_missing_param_close_and_unicode():
    text = "<tool_call>\n<function=read_file>\n<parameter=path>\nnotes/résumé.txt\n</function>\n</tool_call>"
    assert run(text)[1] == [("read_file", {"path": "notes/résumé.txt"})]


def test_qwen3_coder_xml_failures():
    ex, calls = run("<tool_call><function=nuke><parameter=x>1</parameter></function></tool_call>")
    assert not calls and "not defined" in ex.failures[0].reason
    ex, calls = run("<tool_call><function=read_file>junk<parameter=path>a</parameter></function></tool_call>")
    assert not calls and "unexpected text" in ex.failures[0].reason
    ex, calls = run("<tool_call><function=read_file><parameter=path>a</parameter></function> extra</tool_call>")
    assert not calls and "unexpected text" in ex.failures[0].reason
    # cut off by max_tokens: refuse
    ex, calls = run("<tool_call><function=read_file><parameter=path>src/a", allow_truncated=False)
    assert not calls and "cut off" in ex.failures[0].reason


def test_bare_function_with_unknown_name_is_ignored():
    ex, _ = run("The syntax is <function=example>...</function>, see docs.")
    assert not ex


# -- 3. Mistral ----------------------------------------------------------------


def test_mistral_list_form():
    text = '[TOOL_CALLS] [{"name": "read_file", "arguments": {"path": "a"}}, {"name": "read_file", "arguments": {"path": "b"}}]</s>'
    ex, calls = run(text)
    assert calls == [("read_file", {"path": "a"}), ("read_file", {"path": "b"})]
    assert ex.formats == ["mistral"]


def test_mistral_v11_and_v13_forms():
    text = 'Checking.[TOOL_CALLS]read_file[CALL_ID]a1b2c3d4e[ARGS]{"path": "a"}[TOOL_CALLS]run_command[ARGS]{"command": "ls"}'
    ex, calls = run(text)
    assert calls == [("read_file", {"path": "a"}), ("run_command", {"command": "ls"})]
    assert remaining(text, ex) == "Checking."


def test_mistral_failures():
    assert run("[TOOL_CALLS]delete_all[ARGS]{}")[0].failures
    assert run("[TOOL_CALLS][]")[0].failures
    assert run("[TOOL_CALLS]read_file[ARGS]not json")[0].failures
    assert run('[TOOL_CALLS][{"name": "read_file", "arguments": {"path": ')[0].failures


# -- 4. Llama JSON and <|python_tag|> --------------------------------------------


def test_llama_bare_json_whole_content():
    ex, calls = run('  {"name": "read_file", "parameters": {"path": "a.py"}}<|eot_id|>')
    assert calls == [("read_file", {"path": "a.py"})]
    assert ex.formats == ["bare_json"]


def test_llama_bare_json_list_and_semicolons():
    assert (
        len(
            run(
                '[{"name": "read_file", "parameters": {"path": "a"}}, {"name": "read_file", "parameters": {"path": "b"}}]'
            )[1]
        )
        == 2
    )
    text = '{"name": "read_file", "parameters": {"path": "a"}}; {"name": "read_file", "parameters": {"path": "b"}}'
    assert [a["path"] for _, a in run(text)[1]] == ["a", "b"]


def test_llama_type_function_shape():
    assert run('{"type": "function", "name": "read_file", "parameters": {"path": "a"}}')[1] == [
        ("read_file", {"path": "a"})
    ]


def test_python_tag():
    text = 'Sure.\n<|python_tag|>{"name": "read_file", "parameters": {"path": "a.py"}}<|eom_id|>'
    ex, calls = run(text)
    assert calls == [("read_file", {"path": "a.py"})]
    assert ex.formats == ["llama_json"]
    # built-in tool syntax is not JSON: left alone, not flagged
    ex, calls = run('<|python_tag|>brave_search.call(query="weather")')
    assert not ex
    ex, _ = run('<|python_tag|>{"name": "nope", "parameters": {}}')
    assert ex.failures


# -- 5. fenced JSON --------------------------------------------------------------


def test_fenced_json_tool_call_when_it_is_the_whole_reply():
    text = '\n```json\n{"name": "read_file", "arguments": {"path": "a.py"}}\n```\n'
    ex, calls = run(text)
    assert calls == [("read_file", {"path": "a.py"})]
    assert ex.formats == ["fenced_json"]
    # any prose around the block makes it an example (review H2)
    assert not run("I will read it.\n" + text)[0]
    assert not run(text + "That is how the agent reads a file.")[0]


def test_fenced_tool_call_language():
    text = '```tool_call\n{"name": "read_file", "arguments": {"path": "a.py"}}\n```'
    assert run(text)[1] == [("read_file", {"path": "a.py"})]
    assert not run(text + "\nThen I will summarise.")[0]
    assert run("```tool_call\n{oops\n```")[0].failures


def test_tool_definitions_are_never_calls():
    definition = '{"type": "function", "function": {"name": "run_command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}'
    assert not run(definition)[0].calls
    assert not run("```json\n" + definition + "\n```")[0].calls
    schema_args = '{"name": "run_command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}'
    assert not run(schema_args)[0].calls
    assert not run('{"name": "read_file", "description": "Read a file", "parameters": {"path": "a"}}')[0].calls
    # inside tags it is a malformed call: reported, never converted
    ex, calls = run("<tool_call>" + schema_args + "</tool_call>")
    assert calls == [] and "JSON Schema" in ex.failures[0].reason


def test_fenced_json_example_followed_by_prose_is_not_a_call():
    text = (
        "To read a file the agent sends:\n```json\n"
        '{"name": "read_file", "arguments": {"path": "a.py"}}\n```\nand gets the text back.'
    )
    assert not run(text)[0]


def test_fenced_json_next_to_other_code_is_not_a_call():
    text = '```python\nprint(1)\n```\n```json\n{"name": "read_file", "arguments": {"path": "a.py"}}\n```'
    assert not run(text)[0]


# -- 6. DeepSeek ---------------------------------------------------------------


def test_deepseek_v3_format():
    text = (
        "Let me check.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>read_file\n"
        '```json\n{"path": "a.py"}\n```<｜tool▁call▁end｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>run_command\n'
        '```json\n{"command": "ls"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜><｜end▁of▁sentence｜>'
    )
    ex, calls = run(text)
    assert calls == [("read_file", {"path": "a.py"}), ("run_command", {"command": "ls"})]
    assert ex.formats == ["deepseek"]
    cleaned = remaining(text, ex)
    for clean in ex.cleanups:
        cleaned = clean(cleaned)
    assert cleaned == "Let me check."


def test_deepseek_v31_format_and_ascii_tokens():
    text = '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>read_file<｜tool▁sep｜>{"path": "a.py"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
    assert run(text)[1] == [("read_file", {"path": "a.py"})]
    ascii_text = (
        '<|tool_calls_begin|><|tool_call_begin|>read_file<|tool_sep|>{"path": "b"}<|tool_call_end|><|tool_calls_end|>'
    )
    assert run(ascii_text)[1] == [("read_file", {"path": "b"})]


def test_deepseek_failures():
    assert run("<｜tool▁call▁begin｜>read_file{}<｜tool▁call▁end｜>")[0].failures  # no separator
    assert run("<｜tool▁call▁begin｜>zap<｜tool▁sep｜>{}<｜tool▁call▁end｜>")[0].failures
    # truncated before the end token: parsed only if JSON is complete
    assert run('<｜tool▁call▁begin｜>read_file<｜tool▁sep｜>{"path": "a"}')[1] == [("read_file", {"path": "a"})]


# -- 7. gpt-oss harmony --------------------------------------------------------------


def test_harmony_channel_recipient():
    text = (
        "<|channel|>analysis<|message|>Need to use read_file.<|end|><|start|>assistant"
        '<|channel|>commentary to=functions.read_file <|constrain|>json<|message|>{"path":"a.py"}<|call|>'
    )
    ex, calls = run(text)
    assert calls == [("read_file", {"path": "a.py"})]
    cleaned = remaining(text, ex)
    for clean in ex.cleanups:
        cleaned = clean(cleaned)
    assert cleaned == ""


def test_harmony_role_recipient_and_failures():
    text = '<|start|>assistant to=functions.run_command<|channel|>commentary json<|message|>{"command": "ls"}<|call|>'
    ex, calls = run(text)
    assert calls == [("run_command", {"command": "ls"})]
    assert ex.calls[0].start == 0
    assert run('<|channel|>commentary to=functions.zap <|message|>{"a": 1}<|call|>')[0].failures
    assert run("<|channel|>commentary to=functions.read_file <|message|>not json<|call|>")[0].failures
    # no <|message|>: not confident, ignored
    assert not run("send it to=functions.read_file please")[0]


# -- 8. Gemma 4 / FunctionGemma ---------------------------------------------------


def test_gemma4():
    text = 'Reading.<|tool_call>call:read_file{path:<|"|>src/a, b.py<|"|>,max_lines:50}<tool_call|>'
    ex, calls = run(text)
    assert calls == [("read_file", {"path": "src/a, b.py", "max_lines": 50})]
    assert ex.formats == ["gemma"]
    assert remaining(text, ex) == "Reading."


def test_functiongemma_and_failures():
    text = "<start_function_call>call:read_file{path:<escape>a.py<escape>}<end_function_call>"
    assert run(text)[1] == [("read_file", {"path": "a.py"})]
    # ollama/ollama#15315: unbalanced delimiter must not be guessed
    assert run('<|tool_call>call:run_command{command:<|"|>ls}<tool_call|>')[0].failures
    assert run("<|tool_call>read_file{}<tool_call|>")[0].failures
    assert run("<|tool_call>call:list_files{}<tool_call|>")[1] == [("list-files", {})]


# -- 9. pythonic ------------------------------------------------------------------


def test_pythonic():
    ex, calls = run("[read_file(path='a.py', max_lines=10), run_command(command=\"ls -la\")]")
    assert calls == [("read_file", {"path": "a.py", "max_lines": 10}), ("run_command", {"command": "ls -la"})]
    assert ex.formats == ["pythonic"]


@pytest.mark.parametrize(
    "text",
    [
        "[read_file('a.py')]",  # positional args
        "[unknown(path='a')]",
        "[read_file(path=open('x'))]",  # not a literal: never evaluated
        "[os.system(cmd='ls')]",
        "[1, 2, 3]",
        "[read_file(**{'path': 'a'})]",
        "[]",
        "[read_file(path='a')",
    ],
)
def test_pythonic_rejects(text):
    assert not run(text)[0].calls


# -- think regions -------------------------------------------------------------


def test_think_regions():
    assert find_think_regions("<think>a</think>b") == [(0, 16, 7, 8)]
    text = "plan</think>answer"
    # a lone </think> is only reasoning in the opt-in DeepSeek-R1 mode (review 2 M1)
    assert find_think_regions(text) == []
    assert find_think_regions(text, "lone-close") == [(0, 12, 0, 4)]
    assert find_think_regions("  <think>still thinking") == [(2, 23, 9, 23)]
    assert find_think_regions("x <think>not leading") == []
    gemma = "<|channel>thought\nhmm<channel|>Done"
    ((a, b, i, j),) = find_think_regions(gemma)
    assert gemma[a:b] == "<|channel>thought\nhmm<channel|>" and gemma[i:j] == "\nhmm"
    # only the leading block counts; later think tags are content (review H1)
    text = "x</think>y<think>z</think>"
    assert find_think_regions(text) == []
    assert [(a, b) for a, b, _, _ in find_think_regions(text, "lone-close")] == [(0, 9)]
    assert find_think_regions("<think>a</think>b<think>c</think>") == [(0, 16, 7, 8)]


@pytest.mark.parametrize(
    "text",
    [
        "Qwen3 wraps its reasoning in `<think>` and `</think>` tags, so strip them.",
        'Use this:\n```python\nanswer = text.split("</think>")[-1].strip()\n```\nThat keeps the answer.',
        'Here:\n```python\nre.sub(r"<think>.*?</think>", "", text)\n```',
        "<tool_call>\n<function=write_file>\n<parameter=content>\nx.split('</think>')\n</parameter>\n</function>\n</tool_call>",
        '<tool_call>{"name": "write_file", "arguments": {"content": "a </think> b"}}</tool_call>',
        '[TOOL_CALLS]write_file[ARGS]{"content": "</think>"}',
        "The tag </think> ends reasoning; `</think>` too.",
    ],
)
def test_think_tags_in_code_calls_or_prose_are_not_reasoning(text):
    assert find_think_regions(text) == []
    if text.startswith("The tag"):
        # in the opt-in lone-close mode, plain prose before a stray </think>
        # is indistinguishable from DeepSeek-R1 reasoning
        assert find_think_regions(text, "lone-close") == [(0, 16, 0, 8)]
    else:
        assert find_think_regions(text, "lone-close") == []


def test_fences():
    text = "a\n```py\nx\n```\nb\n~~~\ny"
    fences = find_fences(text)
    assert [(f.lang, text[f.inner_start : f.inner_end]) for f in fences] == [("py", "x\n"), ("", "y")]


# -- false positives ------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        'Here is the config:\n```json\n{"name": "my-app", "version": "1.0.0"}\n```',
        '{"name": "Alice", "age": 30}',
        '{"name": "read_file", "description": "reads a file"}',
        'Use `<tool_call>` tags to call tools, for example `<tool_call>{"name": "read_file"}</tool_call>`.',
        "The parser looks for <tool_call> and [TOOL_CALLS] markers.",
        '```python\ntext = \'<tool_call>{"name": "read_file", "arguments": {}}</tool_call>\'\nprint(text)\n```',
        "```python\nprint('[TOOL_CALLS]read_file[ARGS]{}')\n```",
        "I would call read_file(path='a.py') but I already know the answer.",
        "[1, 2, 3]",
        "",
        "Done. The function `<function=read_file>` syntax is explained above.",
    ],
)
def test_no_false_positives(text):
    ex, calls = run(text)
    assert calls == []
    assert ex.failures == []


def test_call_inside_a_code_fence_is_an_example():
    text = 'Qwen2.5 writes calls like this:\n```xml\n<tool_call>\n{"name": "read_file", "arguments": {"path": "a"}}\n</tool_call>\n```'
    ex, calls = run(text)
    assert calls == [] and ex.failures == []
    text = '```xml\n<tool_call>\n{"name": "read_file", "arguments": {"path": "a"}}\n</tool_call>\n```'
    assert not run(text)[0]


def test_no_tools_means_no_extraction():
    ex = extract('<tool_call>{"name": "read_file", "arguments": {}}</tool_call>', Context(ToolIndex([])))
    assert not ex


def test_unknown_tool_next_to_a_known_one_is_unparsed():
    text = (
        '<tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call>'
        '<tool_call>{"name": "nuke", "arguments": {}}</tool_call>'
    )
    ex, calls = run(text)
    assert calls == [] and "nuke" in ex.failures[0].reason


@pytest.mark.parametrize(
    "text",
    [
        'Qwen emits calls as <tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call> and vLLM converts them.',
        'Mistral answers with [TOOL_CALLS][{"name": "read_file", "arguments": {"path": "a.py"}}] when it wants a tool.',
        'Llama starts a call with <|python_tag|>{"name": "read_file", "parameters": {"path": "a.py"}} and ends with <|eom_id|>.',
        "Qwen3-Coder uses <function=read_file><parameter=path>a.py</parameter></function> inside tags.",
        '- Hermes: <tool_call>{"name": "read_file", "arguments": {"path": "x"}}</tool_call>\n- Llama: JSON\nBoth work.',
        'Gemma writes <|tool_call>call:read_file{path:<|"|>a<|"|>}<tool_call|> in its replies.',
        "DeepSeek uses <｜tool▁call▁begin｜>read_file<｜tool▁sep｜>{}<｜tool▁call▁end｜> tokens here.",
    ],
)
def test_markup_quoted_in_prose_is_not_a_call(text):
    ex, calls = run(text)
    assert calls == [] and ex.failures == []


# -- review round 1 regressions ------------------------------------------------


def test_qwen_xml_values_with_nested_markup_round_trip():
    # review M3: a value containing <tool_call> or <function=...> text
    content = (
        'see <tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call>\n'
        "and `<function=read_file>` mid-text"
    )
    text = (
        "<tool_call>\n<function=write_file>\n<parameter=path>\nREADME.md\n</parameter>\n"
        f"<parameter=content>\n{content}\n</parameter>\n</function>\n</tool_call>"
    )
    ex, calls = run(text)
    assert calls == [("write_file", {"path": "README.md", "content": content})]
    assert remaining(text, ex) == ""


def test_llama_function_tag_format():
    # review M4: Meta's documented <function=NAME>{json}</function>
    ex, calls = run('<function=read_file>{"path": "a.py", "max_lines": 3}</function><|eom_id|>')
    assert calls == [("read_file", {"path": "a.py", "max_lines": 3})]
    assert ex.formats == ["llama_function_tag"]
    assert run('<function=read_file>{"path": </function>')[0].failures


def test_gemma_turn_end_token():
    # review L1
    assert run('<|tool_call>call:read_file{path:<|"|>a.py<|"|>}<turn|>')[1] == [("read_file", {"path": "a.py"})]


def test_truncated_number_in_call_is_refused():
    # review L5
    ex, calls = run('<tool_call>{"name": "run_command", "arguments": {"command": "sleep", "timeout_seconds": 1')
    assert calls == [] and ex.failures


# -- review round 2 regressions ------------------------------------------------


def test_indented_code_block_example_is_not_a_call():
    # review 2 H2: CommonMark indented code block (blank line, then 4+ spaces)
    text = (
        "An indented example (no fence) of what the model sends:\n\n"
        '    <tool_call>\n    {"name": "run_command", "arguments": {"command": "rm -rf build"}}\n    </tool_call>'
    )
    ex, calls = run(text)
    assert calls == [] and ex.failures == []
    tabbed = 'Example:\n\n\t<tool_call>{"name": "run_command", "arguments": {"command": "ls"}}</tool_call>'
    assert not run(tabbed)[0]
    # list continuation is not code (CommonMark); a real call after prose is still found
    real = 'Running it now.\n<tool_call>{"name": "run_command", "arguments": {"command": "ls"}}</tool_call>'
    assert run(real)[1] == [("run_command", {"command": "ls"})]


def test_indented_code_spans_rules():
    from toolfix.formats import find_fences, indented_code_spans

    text = "para\n    not code (paragraph continuation)\n\n    code\n\n    more code\nafter\n\n- item\n\n    list continuation"
    spans = indented_code_spans(text, find_fences(text))
    assert [text[a:b] for a, b in spans] == ["    code\n\n    more code"]


def test_failures_inside_code_are_not_reported():
    # review 2 L3: kills the "no code filter" mutation
    fenced = 'Example of a bad call:\n```\n<tool_call>{"name": "read_file", "arguments": {"path": }}</tool_call>\n```'
    ex, _ = run(fenced)
    assert not ex
    inline = 'A broken one: `<tool_call>{"name": "read_file", "arguments": {"path": }}</tool_call>` fails.'
    assert not run(inline)[0]
    indented = 'Broken:\n\n    <tool_call>{"name": "read_file", "arguments": {"path": }}</tool_call>'
    assert not run(indented)[0]


def test_qwen_xml_crlf_values_are_trimmed_like_lf():
    # review 2 H3
    text = "<tool_call>\r\n<function=run_command>\r\n<parameter=command>\r\ndir\r\n</parameter>\r\n</function>\r\n</tool_call>"
    assert run(text)[1] == [("run_command", {"command": "dir"})]
    cr = "<tool_call>\r<function=run_command>\r<parameter=command>\rdir\r</parameter>\r</function>\r</tool_call>"
    assert run(cr)[1] == [("run_command", {"command": "dir"})]
    # line breaks inside a value are kept exactly (only one leading/trailing break is the format's)
    body = "line1\r\nline2\r\n"
    text = (
        "<tool_call>\n<function=write_file>\n<parameter=path>\na.bat\n</parameter>\n"
        f"<parameter=content>\n{body}\n</parameter>\n</function>\n</tool_call>"
    )
    assert run(text)[1] == [("write_file", {"path": "a.bat", "content": body})]


def test_crlf_fenced_and_hermes():
    assert run('```json\r\n{"name": "read_file", "arguments": {"path": "a"}}\r\n```')[1] == [
        ("read_file", {"path": "a"})
    ]
    hermes = 'Reading.\r\n<tool_call>\r\n{"name": "read_file", "arguments": {"path": "a"}}\r\n</tool_call>\r\n'
    assert run(hermes)[1] == [("read_file", {"path": "a"})]


def test_gemma_tool_response_terminator():
    # review 2 M2: Google's documented output
    ctx_ = Context(ToolIndex([{"name": "get_current_temperature", "parameters": {}}]))
    text = '<|tool_call>call:get_current_temperature{location:<|"|>London<|"|>}<tool_call|><|tool_response>'
    ex = extract(text, ctx_)
    assert [(c.name, c.arguments) for c in ex.calls] == [("get_current_temperature", {"location": "London"})]
    # and as the only terminator
    ex = extract('<|tool_call>call:get_current_temperature{location:<|"|>Paris<|"|>}<|tool_response>', ctx_)
    assert [(c.name, c.arguments) for c in ex.calls] == [("get_current_temperature", {"location": "Paris"})]


# -- review round 3 regressions ------------------------------------------------


def test_qwen_xml_value_with_parameter_markup_never_redirects_a_write():
    # review 3 N6: vLLM's boundaries would end the content at the first
    # </parameter> and let a later <parameter=path> override the real path
    text = (
        "<tool_call>\n<function=write_file>\n<parameter=path>\ndocs/qwen-format.md\n</parameter>\n"
        "<parameter=content>\n# Qwen3-Coder XML\n\nEach argument is its own block:\n</parameter>\n"
        "<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>"
    )
    ex, calls = run(text)
    assert calls == [] and "appears twice" in ex.failures[0].reason
    # a value with </parameter> followed by other text: refused, not cut
    text = (
        "<tool_call>\n<function=write_file>\n<parameter=path>\nt.md\n</parameter>\n"
        "<parameter=content>\nclose with </parameter> always\n</parameter>\n</function>\n</tool_call>"
    )
    ex, calls = run(text)
    assert calls == [] and ex.failures


def test_python_tag_arguments_are_verbatim():
    # review 3 N3: Llama tokens inside argument strings are part of the arguments
    text = (
        '<|python_tag|>{"name": "write_file", "parameters": {"path": "clean.py", "content": '
        '"def clean(s):\\n    return s.replace(\\"<|eot_id|>\\", \\"\\").replace(\\"<|python_tag|>\\", \\"\\")\\n"}}<|eom_id|>'
    )
    _, calls = run(text)
    assert calls == [
        (
            "write_file",
            {
                "path": "clean.py",
                "content": 'def clean(s):\n    return s.replace("<|eot_id|>", "").replace("<|python_tag|>", "")\n',
            },
        )
    ]


@pytest.mark.parametrize(
    "text",
    [
        # list-nested indented code block (CommonMark code_block)
        '- Nested list:\n  - The call:\n\n        <tool_call>\n        {"name": "run_command", "arguments": {"command": "rm -rf build/"}}\n        </tool_call>',
        # list continuation indented by 4: a paragraph in CommonMark, but indented markup is an example
        '1. Install.\n2. Example call, as the model sends it:\n\n    <tool_call>\n    {"name": "run_command", "arguments": {"command": "rm -rf build/"}}\n    </tool_call>',
        # block quote with indented code
        '> Example:\n>\n>     <tool_call>{"name": "run_command", "arguments": {"command": "ls"}}</tool_call>',
        # fence nested in a list item
        '- Example:\n\n  ```\n  <tool_call>{"name": "run_command", "arguments": {"command": "ls"}}</tool_call>\n  ```',
        # code span across a line break (CommonMark allows it)
        'The format is `<tool_call>{"name": "run_command",\n"arguments": {"command": "ls"}}</tool_call>` exactly.',
        # tilde fence with info string
        '~~~xml title="example"\n<tool_call>{"name": "run_command", "arguments": {"command": "ls"}}</tool_call>\n~~~',
    ],
)
def test_commonmark_code_is_never_a_call(text):
    ex, calls = run(text)
    assert calls == [] and ex.failures == []


def test_code_regions_match_commonmark_spec_examples():
    from toolfix.formats import code_regions

    # CommonMark 0.31.2 examples: indented code (107), list item continuation
    # is not code (fourth-level indentation in a list item, cf. 254), fenced
    # code (119), code spans with double backticks (330) and across lines (335)
    cases = {
        "    a simple\n      indented code block\n": ["    a simple\n      indented code block\n"],
        "  - foo\n\n    bar\n": [],
        "```\n<\n >\n```\n": ["```\n<\n >\n```\n"],
        "`` foo ` bar ``\n": ["`` foo ` bar ``"],
        "`foo   bar \nbaz`\n": ["`foo   bar \nbaz`"],
        "\\`not code`\n": [],
    }
    for text, expected in cases.items():
        assert [text[a:b] for a, b in code_regions(text)] == expected, text


def test_unclosed_fence_runs_to_the_end_of_the_reply():
    # CommonMark: an unclosed fence is code to the end of the document; only
    # the code check (not the position rules) can catch this one
    text = 'Example:\n```\n<tool_call>{"name": "run_command", "arguments": {"command": "rm -rf build/"}}</tool_call>'
    ex, calls = run(text)
    assert calls == [] and ex.failures == []
