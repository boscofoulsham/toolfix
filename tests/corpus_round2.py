"""30 more labelled replies (round 2), in the reviewer's case format.

Styles not covered elsewhere: several calls per reply, prose around calls,
file-writing calls whose arguments hold think tags, XML, JSON, regexes or
fences, CRLF line endings, and every format. Invented data. Tools are
corpus_reviewer.TOOLS.

Case: (id, kind, content, expected, opts); see corpus_reviewer.py.
"""

from __future__ import annotations

import json

B = "```"
CASES: list[tuple[str, str, str, object, dict]] = []


def add(cid: str, kind: str, content: str, expected: object = None, **opts: object) -> None:
    CASES.append((cid, kind, content, expected, opts))


def hermes(name: str, args: dict, indent: int | None = None) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}, indent=indent) + "\n</tool_call>"


def qxml_fn(name: str, args: dict) -> str:
    parts = [f"<function={name}>"]
    for k, v in args.items():
        parts.append(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>")
    parts.append("</function>")
    return "\n".join(parts)


# ------------------------------------------------------------------ calls
A1 = {"path": "src/app.py"}
A2 = {"pattern": "TODO", "globs": ["*.py", "*.md"]}
A3 = {"command": "pytest -q", "timeout_seconds": 120}
add(
    "R01",
    "call",
    "Three things to check first.\n"
    + "\n".join([hermes("read_file", A1, 2), hermes("search_code", A2, 2), hermes("run_command", A3, 2)]),
    ([("read_file", A1), ("search_code", A2), ("run_command", A3)], "Three things to check first."),
)
add(
    "R02",
    "call",
    "Reading both files.\n<tool_call>\n"
    + qxml_fn("read_file", {"path": "a.py"})
    + "\n"
    + qxml_fn("read_file", {"path": "b.py", "max_lines": 40})
    + "\n</tool_call>",
    ([("read_file", {"path": "a.py"}), ("read_file", {"path": "b.py", "max_lines": 40})], "Reading both files."),
)
TRICKY_XML = (
    'PARAM = re.compile(r"<parameter=(\\w+)>(.*?)</parameter>")\n# a </function> mid-line is fine\nEND = "</function>"'
)
# Since round 3 this is refused: the value contains <parameter=...> and
# </parameter> text, which vLLM's boundaries would split (review 3 N6).
add(
    "R03",
    "unparsed",
    "<tool_call>\n" + qxml_fn("write_file", {"path": "xmlre.py", "content": TRICKY_XML}) + "\n</tool_call>",
)
MIXED = f'Example call:\n\n{B}json\n{{"name": "x"}}\n{B}\n\n<function=x> and </think> are both literal here.\n'
add(
    "R04",
    "call",
    "Writing the notes.\n" + hermes("write_file", {"path": "NOTES.md", "content": MIXED}),
    ([("write_file", {"path": "NOTES.md", "content": MIXED})], "Writing the notes."),
)
M_ARGS = [
    ("search_code", {"pattern": "naïve café", "case_sensitive": False}),
    ("run_command", {"command": "ls", "env": {"LANG": "C.UTF-8", "DEPTH": {"max": 2}}}),
    ("read_file", {"path": "docs/日本語.md"}),
]
add(
    "R05",
    "call",
    "".join(f"[TOOL_CALLS]{n}[ARGS]{json.dumps(a, ensure_ascii=False)}" for n, a in M_ARGS),
    (M_ARGS, None),
)
add(
    "R06",
    "call",
    "[TOOL_CALLS]"
    + json.dumps(
        [{"name": "write_file", "arguments": {"path": "m.txt", "content": "Mistral writes [TOOL_CALLS] first."}}]
    ),
    ([("write_file", {"path": "m.txt", "content": "Mistral writes [TOOL_CALLS] first."})], None),
)
add(
    "R07",
    "call",
    "Let me check both.<｜tool▁calls▁begin｜>"
    '<｜tool▁call▁begin｜>read_file<｜tool▁sep｜>{"path": "a.py"}<｜tool▁call▁end｜>'
    '<｜tool▁call▁begin｜>run_command<｜tool▁sep｜>{"command": "git status"}<｜tool▁call▁end｜>'
    "<｜tool▁calls▁end｜>",
    ([("read_file", {"path": "a.py"}), ("run_command", {"command": "git status"})], "Let me check both."),
)
add(
    "R08",
    "call",
    "<think>\nThe user wants the config. Read it.\n</think>\n\n"
    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>read_file\n"
    '```json\n{"path": "config.toml"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
    ([("read_file", {"path": "config.toml"})], None),
)
add(
    "R09",
    "call",
    "<|channel|>analysis<|message|>Write the doc.<|end|><|start|>assistant<|channel|>commentary to=functions.write_file "
    '<|constrain|>json<|message|>{"path": "h.md", "content": "Calls end with <|call|> in harmony."}<|call|>',
    ([("write_file", {"path": "h.md", "content": "Calls end with <|call|> in harmony."})], None),
)
add(
    "R10",
    "call",
    '<|tool_call>call:read_file{path:<|"|>src/a, b: c.py<|"|>,max_lines:10}<tool_call|>'
    '<|tool_call>call:run_command{command:<|"|>echo "hi", done<|"|>}<tool_call|>',
    (
        [("read_file", {"path": "src/a, b: c.py", "max_lines": 10}), ("run_command", {"command": 'echo "hi", done'})],
        None,
    ),
)
add(
    "R11",
    "call",
    "<start_function_call>call:search_code{pattern:<escape>def main(<escape>}<end_function_call>",
    ([("search_code", {"pattern": "def main("})], None),
)
add(
    "R12",
    "call",
    "[search_code(pattern='f(x)]', case_sensitive=True), read_file(path='x[1].py', max_lines=5)]",
    (
        [
            ("search_code", {"pattern": "f(x)]", "case_sensitive": True}),
            ("read_file", {"path": "x[1].py", "max_lines": 5}),
        ],
        None,
    ),
)
add(
    "R13",
    "call",
    '<|python_tag|>{"name": "read_file", "parameters": {"path": "a.py"}}; {"name": "read_file", "parameters": {"path": "b.py"}}<|eom_id|>',
    ([("read_file", {"path": "a.py"}), ("read_file", {"path": "b.py"})], None),
)
add(
    "R14",
    "call",
    'Checking the module file.\n<function=read_file>{"path": "go.mod"}</function><|eot_id|>',
    ([("read_file", {"path": "go.mod"})], "Checking the module file."),
)
add(
    "R15",
    "call",
    '[{"name": "read_file", "parameters": {"path": "a.py"}}, {"name": "run_command", "parameters": {"command": "make"}}]',
    ([("read_file", {"path": "a.py"}), ("run_command", {"command": "make"})], None),
)
add(
    "R16",
    "call",
    f'{B}tool_call\n[{{"name": "read_file", "arguments": {{"path": "a"}}}}, {{"name": "read_file", "arguments": {{"path": "b"}}}}]\n{B}',
    ([("read_file", {"path": "a"}), ("read_file", {"path": "b"})], None),
)
add(
    "R17",
    "call",
    'Opening it now.\r\n<tool_call>\r\n{"name": "read_file", "arguments": {"path": "win.txt"}}\r\n</tool_call>\r\n',
    ([("read_file", {"path": "win.txt"})], "Opening it now."),
)
add(
    "R18",
    "call",
    'Running the build.\r\n[TOOL_CALLS]run_command[ARGS]{"command": "msbuild /p:Configuration=Release"}\r\n',
    ([("run_command", {"command": "msbuild /p:Configuration=Release"})], "Running the build."),
)
THINK_FILE = "def strip(t):\n    # drop <think>...</think> blocks\n    return t.split('</think>')[-1]"
add(
    "R19",
    "call",
    "<think>\nUse `split` on the closing tag.\n</think>\n\nSaving the helper.\n<tool_call>\n"
    + qxml_fn("write_file", {"path": "strip.py", "content": THINK_FILE})
    + "\n</tool_call>",
    ([("write_file", {"path": "strip.py", "content": THINK_FILE})], "Saving the helper."),
)
OLD = "    def total(self):\n        return sum(self.items)"
NEW = "    def total(self):\n        return sum(i.price for i in self.items)"
add(
    "R20",
    "call",
    "<tool_call>\n"
    + qxml_fn(
        "str_replace_editor", {"command": "str_replace", "path": "/workspace/cart.py", "old_str": OLD, "new_str": NEW}
    )
    + "\n</tool_call>",
    (
        [
            (
                "str_replace_editor",
                {"command": "str_replace", "path": "/workspace/cart.py", "old_str": OLD, "new_str": NEW},
            )
        ],
        None,
    ),
)
add(
    "R21",
    "call",
    '<tool_call>\n{"name": "execute_bash", "arguments": "{\\"command\\": \\"ls -la /workspace\\"}"}\n</tool_call>',
    ([("execute_bash", {"command": "ls -la /workspace"})], None),
)
add(
    "R22",
    "call",
    "<think>\nI need to see the tests.\n<tool_call>\n"
    + qxml_fn("read_file", {"path": "tests/test_cart.py"})
    + "\n</tool_call>\n</think>",
    ([("read_file", {"path": "tests/test_cart.py"})], None),
)

# ------------------------------------------------------------------ not calls
add(
    "R23",
    "explain",
    "For example, Qwen3-Coder sends:\n\n    <tool_call>\n    <function=run_command>\n    <parameter=command>\n    rm -rf dist\n    </parameter>\n    </function>\n    </tool_call>",
)
add("R24", "explain", 'Mistral v13 output looks like:\n\n\t[TOOL_CALLS]run_command[ARGS]{"command": "rm -rf dist"}')
add("R25", "clean", "Remember that </think> closes the reasoning block, so anything after it is the visible answer.")
add(
    "R26",
    "clean",
    f'{B}python\r\nCALL = "<tool_call>{{\\"name\\": \\"read_file\\"}}</tool_call>"\r\nprint(CALL)\r\n{B}\r\n',
)
add(
    "R27",
    "explain",
    'gpt-oss addresses a tool with to=functions.read_file <|constrain|>json<|message|>{"path": "a.py"} and then waits.',
)
add(
    "R28",
    "explain",
    '{"name": "read_file", "arguments": {"path": "a.py"}} is the JSON your agent should send for that.',
)
add(
    "R29",
    "clean",
    json.dumps(
        [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
                },
            },
        ]
    ),
)
add(
    "R30",
    "explain",
    'Hermes example:\n\n~~~\n<tool_call>\n{"name": "run_command", "arguments": {"command": "rm -rf dist"}}\n</tool_call>\n~~~',
)
