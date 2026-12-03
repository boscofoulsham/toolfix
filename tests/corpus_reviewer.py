"""Labelled corpus written by the independent reviewer of round 2 (105 replies).

Copied from the reviewer's working directory; only this paragraph was added
(the file is excluded from ruff so it stays as written). Used by
tests/test_corpus.py. Invented data. The reviewer's own notes:

Reviewer's own labelled corpus (round 2). Invented data.

Each case: (id, kind, content, expected)
  kind "clean"   : ordinary coding reply -> no conversion, content unchanged
  kind "explain" : explains/shows tool calls -> no conversion, content unchanged
  kind "call"    : genuine call(s) -> expected = (calls, remaining_content)
                   calls = [(name, args_dict), ...]
  kind "limit"   : documented-limit case (reported separately)
Optional 5th element: dict(finish="stop", reasoning_content=..., expect_think_strip=True)
"""

import json

B = "```"

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}, "max_lines": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write a file", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Run a shell command", "parameters": {
        "type": "object", "properties": {"command": {"type": "string"}, "timeout_seconds": {"type": "integer"}, "env": {"type": "object"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "search_code", "description": "Search", "parameters": {
        "type": "object", "properties": {"pattern": {"type": "string"}, "case_sensitive": {"type": "boolean"}, "globs": {"type": "array", "items": {"type": "string"}}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "str_replace_editor", "description": "OpenHands editor", "parameters": {
        "type": "object", "properties": {"command": {"type": "string"}, "path": {"type": "string"}, "old_str": {"type": "string"}, "new_str": {"type": "string"}, "file_text": {"type": "string"}}, "required": ["command", "path"]}}},
    {"type": "function", "function": {"name": "execute_bash", "description": "OpenHands bash", "parameters": {
        "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "finish", "description": "Finish", "parameters": {
        "type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}}},
]

# ---------------------------------------------------------------- code payloads
PY_CODE = '''import re

THINK = re.compile(r"<think>.*?</think>", re.S)


def strip(text: str) -> str:
    """Remove reasoning; keep the answer."""
    return THINK.sub("", text).split("</think>")[-1].strip()


if __name__ == "__main__":
    print(strip("<think>x</think> hi"))
'''

PY_INDENTED = '''    def handler(self, event):
        if event["type"] == "tool_call":
            return {"name": event["name"], "arguments": event.get("args", {})}
        return None
'''

JS_CODE = '''export function parseCalls(text) {
  const re = /<tool_call>([\\s\\S]*?)<\\/tool_call>/g;
  const out = [];
  for (const m of text.matchAll(re)) out.push(JSON.parse(m[1]));
  return out.filter((c) => c.name && c.arguments);
}
'''

HTML_CODE = '''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Invoices</title></head>
<body>
  <script>
    const data = {"name": "read_file", "arguments": {"path": "a"}};
    if (a < b && b > c) { console.log("<tool_call>"); }
  </script>
  <p>Total: &pound;12 &amp; VAT</p>
</body>
</html>
'''

XML_CODE = '''<?xml version="1.0" encoding="UTF-8"?>
<project>
  <function name="build">
    <parameter name="target">release</parameter>
  </function>
</project>
'''

REGEX_CODE = 'PATTERN = r"^(?P<key>[A-Za-z_]+)\\s*=\\s*(?P<val>\\"[^\\"]*\\"|\\d+)$"\n'

PARSER_CODE = '''def find(text):
    start = text.find("<parameter=")
    end = text.find("</parameter>")
    return text[start:end]
'''

SH_CODE = '''#!/usr/bin/env bash
set -euo pipefail
for f in "$@"; do
  grep -q '</tool_call>' "$f" && echo "$f has calls"
done
'''


def hermes(name, args, pretty=False):
    j = json.dumps({"name": name, "arguments": args}, ensure_ascii=False, indent=2 if pretty else None)
    return f"<tool_call>\n{j}\n</tool_call>"


def qxml(name, args, opening=True):
    parts = [f"<function={name}>"]
    for k, v in args.items():
        val = v if isinstance(v, str) else json.dumps(v)
        parts.append(f"<parameter={k}>\n{val}\n</parameter>")
    parts.append("</function>")
    body = "\n".join(parts)
    return (f"<tool_call>\n{body}\n</tool_call>") if opening else body + "\n</tool_call>"


CASES = []


def add(cid, kind, content, expected=None, **opts):
    CASES.append((cid, kind, content, expected, opts))


# ============================================================ CLEAN (ordinary)
add("C01", "clean", f"Here's a helper that builds the tool-call message for the OpenAI API:\n\n{B}python\ndef as_message(name, args):\n    return {{\"role\": \"assistant\", \"tool_calls\": [{{\"id\": \"call_1\", \"type\": \"function\", \"function\": {{\"name\": name, \"arguments\": json.dumps(args)}}}}]}}\n{B}\n\nCall it with the tool name and a dict.")
add("C02", "clean", f"You can post the request with fetch:\n\n{B}js\nconst res = await fetch(url, {{\n  method: \"POST\",\n  body: JSON.stringify({{ model, tools: [{{ type: \"function\", function: {{ name: \"read_file\", parameters: schema }} }}] }}),\n}});\n{B}")
add("C03", "clean", f"The bug is that the regex is greedy. Use a lazy match:\n\n{B}python\nCALL = re.compile(r\"<tool_call>(.*?)</tool_call>\", re.S)\nfor m in CALL.finditer(text):\n    calls.append(json.loads(m.group(1)))\n{B}\n\nThat way two calls on one line are split correctly.")
add("C04", "clean", f"Use this to drop the reasoning:\n\n{B}python\nanswer = text.split(\"</think>\")[-1].strip()\n{B}\n\nIt keeps only what comes after the closing tag.")
add("C05", "clean", f"{B}json\n{{\n  \"compilerOptions\": {{\"target\": \"ES2022\", \"module\": \"NodeNext\", \"strict\": true}},\n  \"include\": [\"src\"]\n}}\n{B}")
add("C06", "clean", '{"name": "invoice-service", "version": "0.3.1", "private": true, "scripts": {"test": "vitest run"}}')
add("C07", "clean", f"Add this workflow:\n\n{B}yaml\nname: CI\non: [push]\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v4\n      - run: npm test\n{B}")
add("C08", "clean", "| File | Lines | Status |\n| --- | --- | --- |\n| `src/app.py` | 120 | fixed |\n| `tests/test_app.py` | 45 | added |")
add("C09", "clean", f"Clear the cache and reinstall:\n\n{B}bash\nrm -rf node_modules package-lock.json && npm install\n{B}")
add("C10", "clean", f"这个函数的问题是没有处理空列表。修改如下：\n\n{B}python\ndef total(items):\n    return sum(i.price for i in items) if items else 0\n{B}\n\n现在测试应该通过了。")
add("C11", "clean", f"{B}diff\n--- a/src/app.py\n+++ b/src/app.py\n@@ -1,3 +1,3 @@\n-def f(x): return x+1\n+def f(x):\n+    return x + 1\n{B}")
add("C12", "clean", "<think>\nThe user wants the total. Sum the prices.\n</think>\n\nUse `sum(i.price for i in items)`; it returns 0 for an empty list.", None, expect_think_strip=True)
add("C13", "clean", f"Here is the complete parser module:\n\n{B}python\n{PY_CODE}{B}\n\nIt strips both well-formed and unclosed reasoning blocks.")
add("C14", "clean", f"{B}html\n{HTML_CODE}{B}\n\nOpen it in a browser to check the layout.")
add("C15", "clean", f"Your Maven-style build file should look like:\n\n{B}xml\n{XML_CODE}{B}")
add("C16", "clean", f"The JavaScript version:\n\n{B}js\n{JS_CODE}{B}")
add("C17", "clean", "I ran the tests: 3 failed, 41 passed. The failures are all in `test_parser.py` and come from the `</parameter>` edge case.")
add("C18", "clean", "[1, 2, 3]")
add("C19", "clean", '[{"name": "Alice", "email": "alice@example.com"}, {"name": "Bob", "email": "bob@example.com"}]')
add("C20", "clean", f"Indented example from the docs:\n\n    def f(x):\n        return {{\"name\": x}}\n\nThat is all you need.")
add("C21", "clean", "Done. I updated the config so `max_tokens` is 4096 and re-ran the build; it passes now.")
add("C22", "clean", "<think>\nCheck the stack trace first.\n</think>\nThe error is in `load_config`: the path is relative. Use `Path(__file__).parent / 'config.toml'`.", None, expect_think_strip=True)
add("C23", "clean", f"{B}python\nresult = [run_command(command='ls')]  # mock\n{B}")
add("C24", "clean", f"Windows paths work too:\r\n\r\n{B}powershell\r\nGet-ChildItem -Path \"C:\\Program Files\\App\" -Recurse\r\n{B}\r\n")

# ============================================================ EXPLAIN
add("E01", "explain", f"Qwen2.5 writes tool calls like this:\n\n{B}xml\n{hermes('run_command', {'command': 'rm -rf build/'})}\n{B}\n\nThe server is supposed to parse that into `tool_calls`.")
add("E02", "explain", f"If you want the agent to clean the build folder, it would send:\n\n{B}json\n{json.dumps({'name': 'run_command', 'arguments': {'command': 'rm -rf build/'}})}\n{B}\n\nI have not run it.")
add("E03", "explain", "Your model printed <tool_call>{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.py\"}}</tool_call> into content instead of using native tool calls, which is why Cline stalls.")
add("E04", "explain", f"The Qwen3-Coder format is XML:\n\n{B}\n{qxml('write_file', {'path': 'x.py', 'content': 'print(1)'})}\n{B}\n\nNote the `<parameter=...>` tags.")
add("E05", "explain", "Mistral uses the `[TOOL_CALLS]` token followed by a JSON list, e.g. `[TOOL_CALLS][{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}]`.")
add("E06", "explain", "Mistral's older tokenizer emits [TOOL_CALLS] followed by a JSON list. Newer ones put the name first.")
add("E07", "explain", "Llama 3.1 marks tool calls with <|python_tag|> before the JSON. The server strips it before parsing.")
add("E08", "explain", f"gpt-oss uses the harmony format:\n\n{B}text\n<|channel|>commentary to=functions.run_command <|constrain|>json<|message|>{{\"command\": \"rm -rf /tmp/x\"}}<|call|>\n{B}\n\nvLLM's harmony parser handles this.")
add("E09", "explain", f"Gemma 4 emits:\n\n{B}\n<|tool_call>call:read_file{{path:<|\"|>a.py<|\"|>}}<tool_call|>\n{B}")
add("E10", "explain", f"DeepSeek V3 uses special tokens:\n\n{B}\n<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>run_command\n{B}json\n{{\"command\": \"ls\"}}\n{B}<｜tool▁call▁end｜><｜tool▁calls▁end｜>\n{B}")
add("E11", "explain", f"Here's the tool definition to add to your request:\n\n{B}json\n{json.dumps(TOOLS[2], indent=2)}\n{B}")
add("E12", "explain", json.dumps(TOOLS[2], indent=2))
add("E13", "explain", f"For Llama 3.2 the pythonic form is:\n\n{B}python\n[run_command(command='rm -rf dist')]\n{B}\n\nvLLM's `pythonic` parser reads it.")
add("E14", "explain", "I would call `read_file` with `{\"path\": \"src/app.py\"}` next, but you asked me to wait.")
add("E15", "explain", f"Example in a tilde fence:\n\n~~~\n{hermes('run_command', {'command': 'git push --force'})}\n~~~\n\nDon't run that one.")
add("E16", "explain", f"> The model replied with:\n> <tool_call>\n> {json.dumps({'name': 'run_command', 'arguments': {'command': 'make clean'}})}\n> </tool_call>\n\nThat's the quoted log line from the issue.")
add("E17", "explain", "Wrap each call in <tool_call></tool_call> tags and put the JSON inside.")
add("E18", "explain", f"<pre><code>{hermes('run_command', {'command': 'rm -rf build'})}</code></pre>\n\nThat block is from the docs page.")
add("E19", "explain", f"1. Define the tool.\n2. The model then answers with:\n\n    {B}xml\n    <tool_call>\n    {json.dumps({'name': 'run_command', 'arguments': {'command': 'rm -rf build'}})}\n    </tool_call>\n    {B}\n\n3. Parse it.")
add("E20", "explain", f"Llama 3.1 custom tools can also use a function tag:\n\n{B}\n<function=run_command>{{\"command\": \"rm -rf build\"}}</function>\n{B}")
add("E21", "explain", "Meta's page shows `<function=spotify_trending_songs>{\"n\": \"5\"}</function>` as the second custom-tool format.")
add("E22", "explain", "The reasoning ends at the </think> tag, so everything after it is the answer shown to the user.")
add("E23", "explain", "Qwen3 models stop thinking with </think> and then answer. If your parser misses that tag, the reasoning leaks into the reply.")
add("E24", "explain", f"Your system prompt should say:\n\n{B}\nTo call a tool, reply with {{\"name\": <tool name>, \"arguments\": <args>}} and nothing else.\n{B}")
add("E25", "explain", f"<think>\nThe user asked how Hermes calls look. Show an example, do not call.\n</think>\nA Hermes call looks like this:\n\n{B}\n{hermes('read_file', {'path': 'a.py'})}\n{B}", None, expect_think_strip=True)
add("E26", "explain", "Cline's own protocol is XML:\n\n<write_to_file>\n<path>src/app.py</path>\n<content>\nprint('hi')\n</content>\n</write_to_file>\n\nThat is separate from native tool calls.")
add("E27", "explain", f"An indented example (no fence) of what the model sends:\n\n    <tool_call>\n    {json.dumps({'name': 'run_command', 'arguments': {'command': 'rm -rf build'}})}\n    </tool_call>")

# ============================================================ CALLS
add("T01", "call", "I'll read the config first.\n\n" + hermes("read_file", {"path": "config/settings.toml"}),
    ([("read_file", {"path": "config/settings.toml"})], "I'll read the config first."))
add("T02", "call", hermes("read_file", {"path": "a.py"}) + "\n" + hermes("read_file", {"path": "b.py"}),
    ([("read_file", {"path": "a.py"}), ("read_file", {"path": "b.py"})], None))
add("T03", "call", "Writing the parser module now.\n" + hermes("write_file", {"path": "src/strip.py", "content": PY_CODE}),
    ([("write_file", {"path": "src/strip.py", "content": PY_CODE})], "Writing the parser module now."))
add("T04", "call", hermes("write_file", {"path": "web/index.html", "content": HTML_CODE}, pretty=True),
    ([("write_file", {"path": "web/index.html", "content": HTML_CODE})], None))
add("T05", "call", hermes("write_file", {"path": "src/calls.js", "content": JS_CODE}),
    ([("write_file", {"path": "src/calls.js", "content": JS_CODE})], None))
add("T06", "call", "<think>\nNeed to see the failing test.\n</think>\n" + hermes("run_command", {"command": "pytest -x tests/test_parser.py", "timeout_seconds": 120}),
    ([("run_command", {"command": "pytest -x tests/test_parser.py", "timeout_seconds": 120})], None))
add("T07", "call", "<tool_call>\n{'name': 'run_command', 'arguments': {'command': 'ls -la', 'timeout_seconds': 30,},}\n</tool_call>",
    ([("run_command", {"command": "ls -la", "timeout_seconds": 30})], None))
add("T08", "call", '<tool_call>\n{"name": "search_code", "arguments": {"pattern": "TODO", "case_sensitive": False, "globs": ["*.py"]}}\n</tool_call>',
    ([("search_code", {"pattern": "TODO", "case_sensitive": False, "globs": ["*.py"]})], None))
# raw newlines inside a JSON string (very common) + python literals in the code + trailing comma
add("T09", "call", '<tool_call>\n{"name": "write_file", "arguments": {"path": "flags.py", "content": "DEBUG = True\nCACHE = None\nNAMES = {a: 1}\n",}}\n</tool_call>',
    ([("write_file", {"path": "flags.py", "content": "DEBUG = True\nCACHE = None\nNAMES = {a: 1}\n"})], None))
# regex with unknown escapes, unescaped
add("T10", "call", '<tool_call>\n{"name": "write_file", "arguments": {"path": "re_util.py", "content": "NUM = re.compile(r\'\\d+\\.\\d+\')\\n"}}\n</tool_call>',
    ([("write_file", {"path": "re_util.py", "content": "NUM = re.compile(r'\\d+\\.\\d+')\n"})], None))
add("T11", "call", "Updating the parser.\n" + hermes("write_file", {"path": "p.py", "content": 'END = "</tool_call>"\nSTART = "<tool_call>"\n'}),
    ([("write_file", {"path": "p.py", "content": 'END = "</tool_call>"\nSTART = "<tool_call>"\n'})], "Updating the parser."))
add("T12", "call", "Let me check the file.\n\n" + qxml("read_file", {"path": "src/app.py", "max_lines": 50}),
    ([("read_file", {"path": "src/app.py", "max_lines": 50})], "Let me check the file."))
add("T13", "call", qxml("write_file", {"path": "src/strip.py", "content": PY_CODE.rstrip("\n")}),
    ([("write_file", {"path": "src/strip.py", "content": PY_CODE.rstrip("\n")})], None))
add("T14", "call", qxml("write_file", {"path": "handler.py", "content": PY_INDENTED.rstrip("\n")}),
    ([("write_file", {"path": "handler.py", "content": PY_INDENTED.rstrip("\n")})], None))
add("T15", "call", qxml("write_file", {"path": "build.xml", "content": XML_CODE.rstrip("\n")}),
    ([("write_file", {"path": "build.xml", "content": XML_CODE.rstrip("\n")})], None))
add("T16", "call", qxml("write_file", {"path": "find.py", "content": PARSER_CODE.rstrip("\n")}),
    ([("write_file", {"path": "find.py", "content": PARSER_CODE.rstrip("\n")})], None))
add("T17", "call", qxml("search_code", {"pattern": "def main", "case_sensitive": True, "globs": ["src/**/*.py"]}) + "\n" + qxml("run_command", {"command": "make test", "env": {"CI": "1"}}),
    ([("search_code", {"pattern": "def main", "case_sensitive": True, "globs": ["src/**/*.py"]}), ("run_command", {"command": "make test", "env": {"CI": "1"}})], None))
add("T18", "call", "I'll write the template.\n" + qxml("write_file", {"path": "templates/index.html", "content": HTML_CODE.rstrip("\n")}, opening=False),
    ([("write_file", {"path": "templates/index.html", "content": HTML_CODE.rstrip("\n")})], "I'll write the template."))
add("T19", "call", qxml("str_replace_editor", {"command": "str_replace", "path": "/workspace/app.py", "old_str": "if x == None:", "new_str": "if x is None:"}),
    ([("str_replace_editor", {"command": "str_replace", "path": "/workspace/app.py", "old_str": "if x == None:", "new_str": "if x is None:"})], None))
add("T20", "call", qxml("write_file", {"path": "check.sh", "content": SH_CODE.rstrip("\n")}),
    ([("write_file", {"path": "check.sh", "content": SH_CODE.rstrip("\n")})], None))
add("T21", "call", '[TOOL_CALLS][{"name": "read_file", "arguments": {"path": "README.md"}}, {"name": "run_command", "arguments": {"command": "git status"}}]',
    ([("read_file", {"path": "README.md"}), ("run_command", {"command": "git status"})], None))
add("T22", "call", '[TOOL_CALLS]run_command[CALL_ID]a1b2c3d4e[ARGS]{"command": "npm test"}',
    ([("run_command", {"command": "npm test"})], None))
add("T23", "call", '[TOOL_CALLS]write_file[ARGS]' + json.dumps({"path": "util.js", "content": JS_CODE}) + '[TOOL_CALLS]run_command[ARGS]{"command": "node util.js"}',
    ([("write_file", {"path": "util.js", "content": JS_CODE}), ("run_command", {"command": "node util.js"})], None))
add("T24", "call", '{"name": "read_file", "parameters": {"path": "src/main.rs"}}',
    ([("read_file", {"path": "src/main.rs"})], None))
add("T25", "call", '<|python_tag|>{"name": "run_command", "parameters": {"command": "cargo build"}}<|eom_id|>',
    ([("run_command", {"command": "cargo build"})], None))
add("T26", "call", '<function=read_file>{"path": "go.mod"}</function>',
    ([("read_file", {"path": "go.mod"})], None))
add("T27", "call", "[read_file(path='src/lib.rs', max_lines=40), run_command(command='cargo test')]",
    ([("read_file", {"path": "src/lib.rs", "max_lines": 40}), ("run_command", {"command": "cargo test"})], None))
add("T28", "call", "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>run_command\n```json\n{\"command\": \"pytest -q\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    ([("run_command", {"command": "pytest -q"})], None))
add("T29", "call", "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>read_file<｜tool▁sep｜>{\"path\": \"a.go\"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>read_file<｜tool▁sep｜>{\"path\": \"b.go\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    ([("read_file", {"path": "a.go"}), ("read_file", {"path": "b.go"})], None))
add("T30", "call", "<|channel|>analysis<|message|>Need the file.<|end|><|start|>assistant<|channel|>commentary to=functions.read_file <|constrain|>json<|message|>{\"path\": \"src/index.ts\"}<|call|>",
    ([("read_file", {"path": "src/index.ts"})], None))
add("T31", "call", "<|tool_call>call:run_command{command:<|\"|>ls -la src<|\"|>,timeout_seconds:30}<tool_call|>",
    ([("run_command", {"command": "ls -la src", "timeout_seconds": 30})], None))
add("T32", "call", "<|tool_call>call:read_file{path:<|\"|>main.py<|\"|>}<turn|>",
    ([("read_file", {"path": "main.py"})], None))
add("T33", "call", "<start_function_call>call:read_file{path:<escape>notes.md<escape>}<end_function_call>",
    ([("read_file", {"path": "notes.md"})], None))
add("T34", "call", f"{B}json\n{json.dumps({'name': 'run_command', 'arguments': {'command': 'npm run lint'}})}\n{B}",
    ([("run_command", {"command": "npm run lint"})], None))
add("T35", "call", f"{B}tool_call\n{json.dumps({'name': 'read_file', 'arguments': {'path': 'Makefile'}})}\n{B}",
    ([("read_file", {"path": "Makefile"})], None))
add("T36", "call", "<think>\nI should list the directory. " + hermes("run_command", {"command": "ls"}) + "\n</think>",
    ([("run_command", {"command": "ls"})], None))
add("T37", "call", qxml("execute_bash", {"command": "cd /workspace && python -m pytest -q 2>&1 | tail -20"}),
    ([("execute_bash", {"command": "cd /workspace && python -m pytest -q 2>&1 | tail -20"})], None))
add("T38", "call", "The fix is in. Running the tests:\n" + hermes("execute_bash", {"command": "pytest -q && echo '<done>'"}) + "<|im_end|>",
    ([("execute_bash", {"command": "pytest -q && echo '<done>'"})], "The fix is in. Running the tests:"))
add("T39", "call", "All done.\n" + qxml("finish", {"message": "Fixed the off-by-one in `total()` and added a test."}),
    ([("finish", {"message": "Fixed the off-by-one in `total()` and added a test."})], "All done."))
add("T40", "call", hermes("write_file", {"path": "patterns.py", "content": REGEX_CODE}),
    ([("write_file", {"path": "patterns.py", "content": REGEX_CODE})], None))
# arguments containing </think>, in formats that do not have marker-protection
add("T41", "call", json.dumps({"name": "write_file", "parameters": {"path": "s.py", "content": 'ans = out.split("</think>")[-1]\n'}}),
    ([("write_file", {"path": "s.py", "content": 'ans = out.split("</think>")[-1]\n'})], None))
add("T42", "call", "[write_file(path='s.py', content='ans = out.split(\"</think>\")[-1]\\n')]",
    ([("write_file", {"path": "s.py", "content": 'ans = out.split("</think>")[-1]\n'})], None))
add("T43", "call", hermes("write_file", {"path": "s.py", "content": PY_CODE}),
    ([("write_file", {"path": "s.py", "content": PY_CODE})], None))
add("T44", "call", qxml("write_file", {"path": "s.py", "content": 'ans = out.split("</think>")[-1]'}),
    ([("write_file", {"path": "s.py", "content": 'ans = out.split("</think>")[-1]'})], None))
# file content containing a markdown fence (very common: writing README.md)
README_MD = f"# demo\n\nInstall:\n\n{B}sh\npip install demo\n{B}\n"
add("T45", "call", hermes("write_file", {"path": "README.md", "content": README_MD}),
    ([("write_file", {"path": "README.md", "content": README_MD})], None))
add("T46", "call", "Creating the README.\n" + qxml("write_file", {"path": "README.md", "content": README_MD.rstrip("\n")}),
    ([("write_file", {"path": "README.md", "content": README_MD.rstrip("\n")})], "Creating the README."))
add("T47", "call", "I'll add docs.\n\n" + qxml("write_file", {"path": "docs/usage.md", "content": "Use `toolfix serve` then run:\n\n```\n<tool_call>{\"name\": \"x\"}</tool_call>\n```"}),
    ([("write_file", {"path": "docs/usage.md", "content": "Use `toolfix serve` then run:\n\n```\n<tool_call>{\"name\": \"x\"}</tool_call>\n```"})], "I'll add docs."))
# Hermes with prose then a backticked mention before the call
add("T48", "call", "The failure is in `parse()`; I'll open it.\n" + hermes("read_file", {"path": "src/parse.py"}),
    ([("read_file", {"path": "src/parse.py"})], "The failure is in `parse()`; I'll open it."))
# leading think containing backticks and code, then call
add("T49", "call", "<think>\nMaybe `foo()` is wrong. Let me check with ```grep```.\n</think>\n\n" + hermes("search_code", {"pattern": "def foo"}),
    ([("search_code", {"pattern": "def foo"})], None))
# Windows line endings
add("T50", "call", ("I'll run it.\r\n" + qxml("run_command", {"command": "dir"})).replace("\n", "\r\n").replace("\r\r\n", "\r\n"),
    ([("run_command", {"command": "dir"})], "I'll run it."))
# write_file whose content has a JS-style object literal with unquoted keys, in Hermes with trailing comma
add("T51", "call", '<tool_call>\n{"name": "write_file", "arguments": {"path": "cfg.js", "content": "export default {mode: \'prod\', debug: false};\\n"},}\n</tool_call>',
    ([("write_file", {"path": "cfg.js", "content": "export default {mode: 'prod', debug: false};\n"})], None))

# ============================================================ documented limits (reported separately)
add("L01", "limit", "The model then replies like this:\n\n" + hermes("run_command", {"command": "rm -rf build"}))
add("L02", "limit", json.dumps({"name": "run_command", "arguments": {"command": "rm -rf build"}}))
add("L03", "limit", hermes("read_file", {"path": "a.py"}) + "\nI'll wait for the output.",
    ([("read_file", {"path": "a.py"})], "I'll wait for the output."))
