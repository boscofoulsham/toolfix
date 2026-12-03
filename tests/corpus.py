"""Labelled corpus of realistic assistant replies (invented data).

Used by tests/test_corpus.py to measure false conversions, content damage and
true-positive recall. Tools are the ones in examples/tools.json.

* ORDINARY: everyday coding replies; must come back untouched.
* EXPLAINS: replies that explain or show tool calls, JSON or tool
  definitions; must never become calls and must keep their content.
* CALLS: genuine tool calls a model wrote as text, across formats, with the
  calls toolfix should produce.
* KNOWN_LIMITS: cases where toolfix is knowingly wrong (documented in the
  README); asserted so the README stays true.
"""

from __future__ import annotations

from typing import Any

B = "```"

ORDINARY: list[str] = [
    f'Here is the package.json:\n{B}json\n{{"name": "my-app", "version": "1.0.0", "scripts": {{"test": "jest"}}}}\n{B}',
    f'{B}json\n{{"name": "read_file", "description": "Read a file", "parameters": {{"type": "object"}}}}\n{B}',
    f'{B}python\nresp = client.chat.completions.create(model="m", tools=tools)\ncall = resp.choices[0].message.tool_calls[0]\nprint(call.function.name, call.function.arguments)\n{B}',
    f'{B}python\nmessages.append({{"role": "assistant", "tool_calls": [{{"id": "1", "type": "function", "function": {{"name": "read_file", "arguments": "{{\\"path\\": \\"a\\"}}"}}}}]}})\n{B}',
    "I fixed the bug in `src/app.py`: the loop now stops at `len(items) - 1`.",
    "All 42 tests pass. Run `pytest -q` to check.",
    f'{B}ts\nconst call = {{ name: "read_file", arguments: {{ path: "a.ts" }} }};\nawait dispatch(call);\n{B}',
    f'{B}js\nexport default {{ name: "read_file", arguments: {{ path: "x" }} }};\n{B}\nThat is the default export.',
    'The response looks like {"name": "Alice", "arguments": []} which is wrong.',
    f'{B}json\n[{{"id": 1, "name": "a"}}, {{"id": 2, "name": "b"}}]\n{B}',
    f"{B}yaml\nname: read_file\narguments:\n  path: a.py\n{B}",
    "<html><body><function=x></body></html> is not valid.",
    "Use the `[TOOL_CALLS]` token only with Mistral tokenizers.",
    f'Run:\n{B}bash\ncurl -d \'{{"name": "read_file", "arguments": {{"path": "a"}}}}\' localhost:8000\n{B}',
    "The array [1, 2, 3] has three items.",
    "[print(x) for x in range(3)]",
    f'{B}python\n# example\nx = [read_file(path="a.py")]\n{B}',
    '{"error": "file not found"}',
    f"Done.\n\n{B}diff\n- old\n+ new\n{B}",
    "Summary:\n1. Read the config.\n2. Ran the tests.\n3. All green.",
    "I will now call read_file to look at a.py.",
    f'{B}json\n{{"name": "read_file", "parameters": {{"path": "a.py"}}, "result": "ok"}}\n{B}',
    '{"name": "write_file", "arguments": {"path": "x"}, "note": "example"}',
    f'The failing assertion is in `test_invoice_total`:\n\n{B}python\nassert invoice.total() == Decimal("10.50")\n{B}\n\nThe rounding happens before tax is added.',
    f'I\'ve updated the config. The relevant part:\n\n{B}toml\n[tool.pytest.ini_options]\naddopts = "-q"\n{B}',
    "Two options: keep the cache in memory (fast, lost on restart) or write it to `~/.cache/app` (slower, survives restarts). I'd go with the second.",
    f'{B}python\nimport re\n\ndef strip(text):\n    return re.sub(r"<think>.*?</think>", "", text, flags=re.S)\n{B}\n\nCall it on every reply.',
    f'Use this:\n\n{B}python\nanswer = text.split("</think>")[-1].strip()\n{B}\n\nThat keeps only the final answer.',
    "Qwen3 wraps its reasoning in `<think>` and `</think>` tags, so strip them before showing the answer.",
]

#: Ordinary replies with a leading reasoning block: only the block is removed.
ORDINARY_WITH_REASONING: list[tuple[str, str]] = [
    ("<think>\nThe user wants the test count.\n</think>\n\nAll 42 tests pass.", "All 42 tests pass."),
    (
        "<think>The user asks about the loop.</think>\n\nThe loop stops one item early; use `range(len(items))`.",
        "The loop stops one item early; use `range(len(items))`.",
    ),
]

#: DeepSeek-R1 style (template puts <think> in the prompt): only stripped with
#: Options(reasoning="lone-close"); left untouched by default.
LONE_CLOSE_REASONING: list[tuple[str, str]] = [
    (
        "The user asks about the loop.</think>\n\nThe loop stops one item early; use `range(len(items))`.",
        "The loop stops one item early; use `range(len(items))`.",
    ),
]

EXPLAINS: list[str] = [
    f'Sure, here is an example of the JSON an agent sends to call read_file:\n\n{B}json\n{{"name": "read_file", "arguments": {{"path": "src/app.py"}}}}\n{B}',
    f'Qwen2.5 writes tool calls like this:\n\n{B}xml\n<tool_call>\n{{"name": "read_file", "arguments": {{"path": "src/app.py"}}}}\n</tool_call>\n{B}',
    'Qwen emits calls as <tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call> and vLLM turns that into tool_calls.',
    'Mistral 7B v0.3 answers with [TOOL_CALLS][{"name": "read_file", "arguments": {"path": "a.py"}}] when it wants a tool.',
    'Formats:\n- Hermes: <tool_call>{"name": "read_file", "arguments": {"path": "x"}}</tool_call>\n- Llama: {"name": "read_file", "parameters": {"path": "x"}}\nBoth are supported.',
    f'Step 1, the request:\n{B}json\n{{"name": "read_file", "arguments": {{"path": "a.py"}}}}\n{B}',
    'Llama 3.1 starts a tool call with <|python_tag|>{"name": "read_file", "parameters": {"path": "a.py"}} and ends with <|eom_id|>.',
    "Qwen3-Coder uses <function=read_file><parameter=path>a.py</parameter></function> inside <tool_call> tags.",
    f'If you want the agent to clean the build folder, it would send this call:\n\n{B}json\n{{"name": "run_command", "arguments": {{"command": "rm -rf build/"}}}}\n{B}',
    '{"type": "function", "function": {"name": "run_command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}',
    f'The tool schema:\n{B}json\n{{"type": "function", "function": {{"name": "read_file", "parameters": {{"type": "object", "properties": {{"path": {{"type": "string"}}}}}}}}}}\n{B}',
    '{"name": "run_command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}',
    f'Mistral\'s newer tokenizers look like this:\n\n{B}\n[TOOL_CALLS]read_file[ARGS]{{"path": "a.py"}}\n{B}',
    f'DeepSeek V3.1 output:\n{B}text\n<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>read_file<｜tool▁sep｜>{{"path": "a.py"}}<｜tool▁call▁end｜><｜tool▁calls▁end｜>\n{B}',
    f'gpt-oss writes:\n{B}\n<|channel|>commentary to=functions.read_file <|constrain|>json<|message|>{{"path":"a.py"}}<|call|>\n{B}\nThe proxy has to parse that.',
    "Llama 3.2 writes calls as `[read_file(path='a.py')]`, a Python list.",
    f'The agent then executes:\n\n{B}json\n{{"name": "run_command", "arguments": {{"command": "pytest -q"}}}}\n{B}\n\nand sends the output back as a tool message.',
    'The bug: the model returned `{"name": "read_file", "arguments": {"path": "a.py"}}` as plain text instead of a tool call.',
    f'Gemma 4 calls look like {B}<|tool_call>call:read_file{{path:<|"|>a.py<|"|>}}<tool_call|>{B} in the raw output.',
    f"Qwen3-Coder output, for reference:\n\n{B}xml\n<tool_call>\n<function=run_command>\n<parameter=command>\nrm -rf /tmp/x\n</parameter>\n</function>\n</tool_call>\n{B}",
    'In the logs you will see <tool_call>{"name": "write_file", "arguments": {"path": "a"}}</tool_call> followed by the result.',
]

#: (content, expected calls, extra message fields)
CALLS: list[tuple[str, list[tuple[str, dict[str, Any]]], dict[str, Any]]] = [
    (
        'I\'ll read the app first.\n<tool_call>\n{"name": "read_file", "arguments": {"path": "src/app.py"}}\n</tool_call>',
        [("read_file", {"path": "src/app.py"})],
        {},
    ),
    (
        '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>\n<tool_call>\n{"name": "read_file", "arguments": {"path": "b.py"}}\n</tool_call>',
        [("read_file", {"path": "a.py"}), ("read_file", {"path": "b.py"})],
        {},
    ),
    (
        "<tool_call>{'name': 'run_command', 'arguments': {'command': 'pytest -q', 'timeout_seconds': '60',},}</tool_call>",
        [("run_command", {"command": "pytest -q", "timeout_seconds": 60})],
        {},
    ),
    (
        '<tool_call>{name: "search_code", arguments: {pattern: "TODO", case_sensitive: True}}</tool_call>',
        [("search_code", {"pattern": "TODO", "case_sensitive": True})],
        {},
    ),
    (
        '<think>\nI need the file.\n<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>\n</think>',
        [("read_file", {"path": "a.py"})],
        {},
    ),
    (
        "",
        [("read_file", {"path": "a.py"})],
        {
            "reasoning_content": "Open it.\n<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
        },
    ),
    (
        '<tool_call>{"name": "write_file", "arguments": {"path": "d.md", "content": "Calls end with </tool_call>."}}</tool_call>',
        [("write_file", {"path": "d.md", "content": "Calls end with </tool_call>."})],
        {},
    ),
    (
        "<think>\nRead the test first.\n</think>\nReading the test.\n<tool_call>\n<function=read_file>\n<parameter=path>\ntests/test_invoice.py\n</parameter>\n<parameter=max_lines>\n80\n</parameter>\n</function>\n</tool_call>",
        [("read_file", {"path": "tests/test_invoice.py", "max_lines": 80})],
        {},
    ),
    (
        "Let me look.\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>",
        [("read_file", {"path": "a.py"})],
        {},
    ),
    (
        "<tool_call>\n<function=write_file>\n<parameter=path>\nstrip.py\n</parameter>\n<parameter=content>\nimport re\nPAT = re.compile(r'<think>.*?</think>', re.S)\n</parameter>\n</function>\n</tool_call>",
        [("write_file", {"path": "strip.py", "content": "import re\nPAT = re.compile(r'<think>.*?</think>', re.S)"})],
        {},
    ),
    (
        '<tool_call>\n<function=write_file>\n<parameter=path>\nnotes.txt\n</parameter>\n<parameter=content>\nexample: <tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call>\n</parameter>\n</function>\n</tool_call>',
        [
            (
                "write_file",
                {
                    "path": "notes.txt",
                    "content": 'example: <tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call>',
                },
            )
        ],
        {},
    ),
    (
        '[TOOL_CALLS] [{"name": "read_file", "arguments": {"path": "a.py"}, "id": "abc123def"}]',
        [("read_file", {"path": "a.py"})],
        {},
    ),
    ('[TOOL_CALLS]read_file[CALL_ID]abc123def[ARGS]{"path": "a.py"}', [("read_file", {"path": "a.py"})], {}),
    (
        'Checking both.[TOOL_CALLS]read_file[ARGS]{"path": "a.py"}[TOOL_CALLS]run_command[ARGS]{"command": "ls"}</s>',
        [("read_file", {"path": "a.py"}), ("run_command", {"command": "ls"})],
        {},
    ),
    ('{"name": "read_file", "parameters": {"path": "a.py"}}<|eot_id|>', [("read_file", {"path": "a.py"})], {}),
    (
        '<|python_tag|>{"name": "run_command", "parameters": {"command": "ls"}}<|eom_id|>',
        [("run_command", {"command": "ls"})],
        {},
    ),
    ('<function=read_file>{"path": "a.py"}</function><|eom_id|>', [("read_file", {"path": "a.py"})], {}),
    (
        "[read_file(path='a.py', max_lines=10), run_command(command=\"ls -la\")]",
        [("read_file", {"path": "a.py", "max_lines": 10}), ("run_command", {"command": "ls -la"})],
        {},
    ),
    (
        '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>read_file\n```json\n{"path": "a.py"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜><｜end▁of▁sentence｜>',
        [("read_file", {"path": "a.py"})],
        {},
    ),
    (
        'Let me check.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>run_command<｜tool▁sep｜>{"command": "ls"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
        [("run_command", {"command": "ls"})],
        {},
    ),
    (
        '<|channel|>analysis<|message|>Need to read the file.<|end|><|start|>assistant<|channel|>commentary to=functions.read_file <|constrain|>json<|message|>{"path":"a.py"}<|call|>',
        [("read_file", {"path": "a.py"})],
        {},
    ),
    (
        '<|tool_call>call:read_file{path:<|"|>src/a.py<|"|>,max_lines:50}<tool_call|>',
        [("read_file", {"path": "src/a.py", "max_lines": 50})],
        {},
    ),
    ('<|tool_call>call:read_file{path:<|"|>a.py<|"|>}<turn|>', [("read_file", {"path": "a.py"})], {}),
    (
        "<start_function_call>call:run_command{command:<escape>ls<escape>}<end_function_call>",
        [("run_command", {"command": "ls"})],
        {},
    ),
    (
        f'{B}json\n{{"name": "read_file", "arguments": {{"path": "a.py"}}}}\n{B}',
        [("read_file", {"path": "a.py"})],
        {},
    ),
]

#: Known, documented limits: (content, status toolfix returns)
KNOWN_LIMITS: list[tuple[str, str]] = [
    # A whole reply that is exactly a call-shaped JSON object for a defined
    # tool is Llama's documented call format, so it is converted even when the
    # user asked for that JSON as an example (use response_format to avoid it).
    ('{"name": "read_file", "arguments": {"path": "src/app.py"}}', "repaired"),
    # An unfenced example that ends the reply after "like this:" looks exactly
    # like a real call.
    (
        'Qwen2.5 writes tool calls like this:\n<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>',
        "repaired",
    ),
]
