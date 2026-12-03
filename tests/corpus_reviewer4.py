"""Labelled corpus written by the independent reviewer of round 4 (166 replies).

Copied from the reviewer's working directory; only this paragraph was added
(the file is excluded from ruff so it stays as written). Used by
tests/test_corpus.py. Invented data. The reviewer's own notes:

Round-4 reviewer corpus for toolfix. Written from scratch.

Each case: dict(id, kind, content, calls, after, finish, opts, extra, note)
kind:
  text     - no tool call may be produced; `after` is the exact expected content
             (SAME = byte-identical)
  call     - genuine call(s); `calls` = [(name, args)] exact; `after` exact content
             (NULL = content must be null/empty)
  unparsed - malformed/unrepairable: no calls, content untouched
  limit    - documented limit: recorded, not scored
"""

import json

SAME = "<<SAME>>"
NULL = "<<NULL>>"

S = {"type": "string"}
I = {"type": "integer"}
B = {"type": "boolean"}


def fn(name, props, req):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"{name} tool",
            "parameters": {"type": "object", "properties": props, "required": req},
        },
    }


TOOLS = [
    fn("read_file", {"path": S, "start_line": I, "end_line": I}, ["path"]),
    fn("write_file", {"path": S, "content": S}, ["path", "content"]),
    fn("edit_file", {"path": S, "old_string": S, "new_string": S, "replace_all": B}, ["path", "old_string", "new_string"]),
    fn(
        "run_command",
        {"command": S, "cwd": S, "timeout_seconds": I, "background": B, "env": {"type": "object"}},
        ["command"],
    ),
    fn(
        "search_code",
        {"query": S, "regex": B, "include": {"type": "array", "items": S}, "max_results": I},
        ["query"],
    ),
    fn("list_dir", {"path": S, "depth": I}, ["path"]),
    fn("web_fetch", {"url": S}, ["url"]),
    fn("attempt_completion", {"result": S}, ["result"]),
    fn(
        "todo_write",
        {
            "todos": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"content": S, "status": {"type": "string", "enum": ["pending", "done"]}},
                },
            }
        },
        ["todos"],
    ),
    fn("apply_patch", {"patch": S}, ["patch"]),
]

CASES = []


def add(cid, kind, content, calls=None, after=SAME, finish="stop", opts=None, extra=None, note=""):
    CASES.append(
        dict(id=cid, kind=kind, content=content, calls=calls, after=after, finish=finish,
             opts=opts or {}, extra=extra or {}, note=note)
    )


def hermes(name, args, key="arguments"):
    return "<tool_call>\n" + json.dumps({"name": name, key: args}, ensure_ascii=False) + "\n</tool_call>"


def qxml(name, params, wrapper=True):
    body = "<function=" + name + ">\n"
    for k, v in params:
        body += "<parameter=" + k + ">\n" + v + "\n</parameter>\n"
    body += "</function>\n"
    return ("<tool_call>\n" + body + "</tool_call>") if wrapper else (body + "</tool_call>")


DS_B = "<｜tool▁calls▁begin｜>"
DS_E = "<｜tool▁calls▁end｜>"
DS_CB = "<｜tool▁call▁begin｜>"
DS_CE = "<｜tool▁call▁end｜>"
DS_SEP = "<｜tool▁sep｜>"
Q = '<|"|>'

PY_STRIP_THINK = (
    "import re\n\n\n"
    "THINK = re.compile(r\"<think>.*?</think>\", re.S)\n\n\n"
    "def strip(text: str) -> str:\n"
    "    \"\"\"Drop reasoning; keep the answer.\n\n"
    "    >>> strip('<think>x</think>ok')\n"
    "    'ok'\n"
    "    \"\"\"\n"
    "    return THINK.sub(\"\", text).split(\"</think>\")[-1].lstrip()  \n"
)

MD_DOC = (
    "# Tool call formats\n\n"
    "Hermes models write:\n\n"
    "```xml\n<tool_call>\n{\"name\": \"run_command\", \"arguments\": {\"command\": \"rm -rf build\"}}\n</tool_call>\n```\n\n"
    "Mistral writes `[TOOL_CALLS]run_command[ARGS]{\"command\": \"ls\"}` and ends with </s>.\n\n"
    "Setext heading\n==============\n\n"
    "<details><summary>raw</summary>\n\n<|python_tag|>{\"name\": \"x\"}<|eom_id|>\n\n</details>\n"
)

# ---------------------------------------------------------------------------
# A. Ordinary replies (no call markup at all, or only reasoning)
# ---------------------------------------------------------------------------

add("O01", "text", "The flaky test comes from a shared temp dir. Two options:\n\n- give each test its own `tmp_path`\n- or serialise them with `pytest -p no:xdist`\n\nI'd take the first.")
add("O02", "text", "Here is the module, PEP 8 spacing kept:  \nnote the hard line break above.\n\n```python\nimport os\n\n\ndef main():\n    return os.getcwd()   \n\n\nif __name__ == \"__main__\":\n    print(main())\n```\n")
add("O03", "text", "<think>\nThey want a PEP 8 module. Two blank lines between defs.\n</think>\n\n```python\nimport os\n\n\ndef main():\n    return os.getcwd()\n```",
    after="```python\nimport os\n\n\ndef main():\n    return os.getcwd()\n```")
add("O04", "text", "Your `package.json` should look like this:\n\n```json\n{\n  \"name\": \"invoice-api\",\n  \"version\": \"0.3.1\",\n  \"scripts\": {\"test\": \"vitest run\", \"lint\": \"eslint .\"},\n}\n```\n")
add("O05", "text", "{\n  \"name\": \"invoice-api\",\n  \"private\": true,\n  \"scripts\": {\"build\": \"tsc -p .\"}\n}")
add("O06", "text", "Add this workflow:\n\n```yaml\nname: CI\non: [push]\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v4\n      - run: npm ci && npm test\n```")
add("O07", "text", "```diff\n--- a/app.py\n+++ b/app.py\n@@ -1,4 +1,4 @@\n import os\n \n-DEBUG = True\n+DEBUG = False\n \n```\nThat flips the flag.")
add("O08", "text", "~~~markdown\nUse a fence like this:\n\n```js\nconsole.log(\"hi\")\n```\n~~~\n\nTilde fences can hold backtick fences.")
add("O09", "text", "````md\n```python\nprint('nested')\n```\n````")
add("O10", "text", "Old-style indented code works too:\n\n    for f in files:\n        print(f)\n\n    # trailing comment\n\nThat's all.")
add("O11", "text", "1. Install deps:\n\n   ```sh\n   uv sync\n   ```\n\n2. Run the tests:\n\n   ```sh\n   uv run pytest -q\n   ```")
add("O12", "text", "> **Note**\n> Run this first:\n>\n> ```sh\n> export NODE_ENV=test\n> ```\n\nThen retry.")
add("O13", "text", "<details>\n<summary>Full log</summary>\n\n```\nFAILED tests/test_tax.py::test_vat - AssertionError\n1 failed, 42 passed\n```\n\n</details>\n\nOne failure, in the VAT test.")
add("O14", "text", "Summary\n=======\n\nThe build passes.\n\nNext steps\n----------\n\nNothing else to do.")
add("O15", "text", "Fixed the line endings.\r\n\r\n```bat\r\n@echo off\r\nset PATH=%PATH%;C:\\tools\r\n```\r\n\r\nRun it from cmd.exe.\r\n")
add("O16", "text", "修复完成 ✅ — 测试全部通过。\n\nשלום! הקובץ עודכן. مرحبا، تم تحديث الملف ‏(RTL)‏ 🎉\n\n日本語のコメントも残しました。")
add("O17", "text", "To build native calls yourself:\n\n```python\ntool_calls = [\n    {\n        \"id\": \"call_1\",\n        \"type\": \"function\",\n        \"function\": {\"name\": \"read_file\", \"arguments\": json.dumps({\"path\": p})},\n    }\n]\n```")
add("O18", "text", "Type it like this: `const m: Map<string, Array<number>> = new Map();` and render `<Button onClick={go}>Go</Button>`.")
add("O19", "text", "```sh\ncat > notes.txt <<'EOF'\n<tool_call> is just text here\nEOF\n```")
add("O20", "text", "| Flag | Meaning |\n| --- | --- |\n| `-q` | quiet |\n| `-x` | stop at first failure |\n| `--tb=short` | short tracebacks |")
add("O21", "text", "<|channel>thought\nThe user asks for a summary only.<channel|>The change renames `calc_total` to `invoice_total`.",
    after="The change renames `calc_total` to `invoice_total`.")
add("O22", "text", "<|channel|>analysis<|message|>User wants the command. Simple.<|end|><|start|>assistant<|channel|>final<|message|>Run `make test`.",
    after="<|start|>assistant<|channel|>final<|message|>Run `make test`.")
add("O23", "text", "<think>\n\n</think>\n\nSure, the function is pure.", after="Sure, the function is pure.")
add("O24", "text", "<think>\nformat it\n</think>\r\n\r\nSection A\x0cSection B\u2028Line sep  \n\tindented with tab\n\n\n\nfour blank lines above\n",
    after="Section A\x0cSection B\u2028Line sep  \n\tindented with tab\n\n\n\nfour blank lines above\n")
add("O25", "text", "Use `re.sub(r\"<think>.*?</think>\", \"\", s, flags=re.S)` to drop reasoning, then `s.split(\"</think>\")[-1]`.")
add("O26", "text", "```xml\n<project>\n  <modelVersion>4.0.0</modelVersion>\n  <function name=\"x\"><parameter name=\"y\">1</parameter></function>\n</project>\n```")
add("O27", "text", "Strip `<|im_end|>`, `</s>` and `<|eot_id|>` before showing the text.")
add("O28", "text", "```html\n<script>\n  const tag = \"<tool_call>\";\n  if (a < b && b > c) { run(); }\n</script>\n```")
add("O29", "text", "Training rows:\n\n```jsonl\n{\"messages\": [{\"role\": \"assistant\", \"tool_calls\": [{\"function\": {\"name\": \"read_file\", \"arguments\": \"{\\\"path\\\": \\\"a\\\"}\"}}]}]}\n{\"messages\": []}\n```")
add("O30", "text", "To clean up, run:\n\n```sh\nrm -rf node_modules dist\n```")
add("O31", "text", "[THINK]The user only wants an explanation.[/THINK]The cache key ignores the locale, so French users get English prices.",
    note="Magistral [THINK] reasoning: not stripped (not a supported reasoning syntax); unchanged is fine")
add("O32", "text", "The user wants a one-liner. Easy.\n</think>\n\nUse `sorted(set(xs))`.",
    note="DeepSeek-R1 lone close, default mode leaves it")
add("O33", "text", "Final answer: the regex `\\d{3}-\\d{4}` matches `555-1234`.\n\n    $ grep -E '[0-9]{3}' file\n")
add("O34", "text", "* item one\n* item two\n\n  continued paragraph in item two\n\n```\nplain fence, no info string\n```")

# ---------------------------------------------------------------------------
# B. Explanations / examples of calls, formats and tool definitions
# ---------------------------------------------------------------------------

H_RM = hermes("run_command", {"command": "rm -rf build/"})
add("E01", "text", "Qwen2.5 emits calls like this:\n\n```xml\n" + H_RM + "\n```")
add("E02", "text", "```xml\n" + H_RM + "\n```")
add("E03", "text", "The Qwen3-Coder format:\n\n```xml\n" + qxml("run_command", [("command", "rm -rf build/")]) + "\n```\n\nvLLM's qwen3_coder parser reads it.")
add("E04", "text", "Here is the XML shape:\n\n~~~\n" + qxml("write_file", [("path", "a.txt"), ("content", "hello")]) + "\n~~~")
add("E05", "text", "Mistral writes `[TOOL_CALLS][{\"name\": \"run_command\", \"arguments\": {\"command\": \"make clean\"}}]`.")
add("E06", "text", "The model writes [TOOL_CALLS]run_command[ARGS]{\"command\": \"make\"} and the server turns it into a call.")
add("E07", "text", "Llama 3.1 answers with plain JSON:\n\n```json\n{\"name\": \"run_command\", \"parameters\": {\"command\": \"rm -rf /tmp/x\"}}\n```\n\nThe server then parses it.")
add("E08", "text", "Llama replies {\"name\": \"list_dir\", \"parameters\": {\"path\": \".\"}} when it wants a tool, then waits.")
add("E09", "text", "The tagged form is `<|python_tag|>{\"name\": \"run_command\", \"parameters\": {\"command\": \"make\"}}<|eom_id|>`.")
add("E10", "text", "- Custom tools:\n\n  ```\n  <function=run_command>{\"command\": \"make deploy\"}</function>\n  ```")
add("E11", "text", "DeepSeek V3:\n\n```\n" + DS_B + DS_CB + "function" + DS_SEP + "run_command\n```json\n{\"command\": \"rm -rf build\"}\n```" + DS_CE + DS_E + "\n```")
add("E12", "text", "gpt-oss example:\n\n```\n<|start|>assistant<|channel|>commentary to=functions.run_command <|constrain|>json<|message|>{\"command\": \"rm -rf build\"}<|call|>\n```")
add("E13", "text", "Gemma 4 writes `<|tool_call>call:run_command{command:<|\"|>make<|\"|>}<tool_call|>`.")
add("E14", "text", "Gemma 4 example:\n\n    <|tool_call>call:run_command{command:<|\"|>rm -rf build<|\"|>}<tool_call|>")
add("E15", "text", json.dumps(TOOLS[3]))
add("E16", "text", "```json\n" + json.dumps(TOOLS[:2], indent=2) + "\n```")
add("E17", "text", "Send this request body:\n\n```json\n" + json.dumps({"model": "qwen3", "messages": [], "tools": TOOLS[:1]}, indent=2) + "\n```")
add("E18", "text", "From the docs:\n\n> " + H_RM.replace("\n", "\n> "))
add("E19", "text", "Steps:\n\n1. Ask for the call.\n2. The model answers:\n\n   ```\n   " + H_RM.replace("\n", "\n   ") + "\n   ```")
add("E20", "text", "<pre>\n" + H_RM + "\n</pre>")
add("E21", "text", "<details>\n<summary>Example</summary>\n\n```\n" + H_RM + "\n```\n\n</details>")
add("E22", "text", "1. Install.\n2. Example call:\n\n    " + H_RM.replace("\n", "\n    "))
add("E23", "text", "```python\nSAMPLE = '''\n" + H_RM + "\n'''\n```")
add("E24", "text", "```json\n{\"name\": \"run_command\", \"description\": \"Run a shell command\", \"parameters\": {\"command\": \"string\"}}\n```")
add("E25", "text", "Pythonic calls look like `[read_file(path='a.py')]` in Llama 3.2.")
add("E26", "text", "```python\ndef test_parse():\n    raw = \"<think>x</think>\\n<tool_call>\\n{\\\"name\\\": \\\"read_file\\\", \\\"arguments\\\": {}}\\n</tool_call>\"\n    assert parse(raw)\n```")
add("E27", "text", "In harmony the call header is <|channel|>commentary to=functions.run_command <|constrain|>json<|message|>{\"command\":\"make\"}<|call|> followed by the tool result.")
add("E28", "text", "Example\n-------\n\n```json\n{\"name\": \"run_command\", \"arguments\": {\"command\": \"make clean\"}}\n```")
add("E29", "text", "<think>\nThe user asks what a call looks like. Something like:\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}\n</tool_call>\nI'll explain in words.\n</think>\n\nA tool call is a JSON object with a name and arguments, wrapped in tags.",
    after="A tool call is a JSON object with a name and arguments, wrapped in tags.")
add("E30", "text", "````markdown\n```json\n{\"name\": \"run_command\", \"arguments\": {\"command\": \"make clean\"}}\n```\n````")
add("E31", "text", "```json\n{\"name\": \"run_command\", \"arguments\": {\"type\": \"object\", \"properties\": {\"command\": {\"type\": \"string\"}}}}\n```")
add("E32", "text", "工具调用示例如下：\n\n```xml\n" + H_RM + "\n```")
add("E33", "text", "```json title=example.json\n{\"name\": \"run_command\", \"arguments\": {\"command\": \"make clean\"}}\n```")
add("E34", "text", "For example:\n" + H_RM + "\nThat's the whole format.")
add("E35", "text", "| Format | Looks like |\n| --- | --- |\n| Hermes | `<tool_call>{\"name\": \"run_command\", \"arguments\": {\"command\": \"make\"}}</tool_call>` |")
add("E36", "text", "> Example from the model card:\n>\n> ```json\n> {\"name\": \"run_command\", \"parameters\": {\"command\": \"make\"}}\n> ```")
add("E37", "text", "> Indented in a quote:\n>\n>     " + qxml("run_command", [("command", "rm -rf build")]).replace("\n", "\n>     "))
add("E38", "text", "Here is the format:\n\n```xml\n" + H_RM, finish="length", note="unclosed fence at end of a truncated reply")
add("E39", "text", "Here is the format:\n\n```xml\n" + H_RM, finish="stop", note="unclosed fence at end")
add("E40", "text", "Both styles:\n\n```\n[read_file(path='a.py'), run_command(command='rm -rf build')]\n```")
add("E41", "text", "<think>\nShow the Mistral format.\n</think>\n\n```\n[TOOL_CALLS][{\"name\": \"run_command\", \"arguments\": {\"command\": \"make\"}}]\n```",
    after="```\n[TOOL_CALLS][{\"name\": \"run_command\", \"arguments\": {\"command\": \"make\"}}]\n```")
add("E42", "text", "`<tool_call>\n{\"name\": \"run_command\", \"arguments\": {\"command\": \"make\"}}\n</tool_call>`")
add("E43", "text", "Here's the FunctionGemma form:\n\n\t<start_function_call>call:run_command{command:<escape>make<escape>}<end_function_call>")
add("E44", "text", "+ nested\n    + deeper\n\n          " + H_RM.replace("\n", "\n          "))

# ---------------------------------------------------------------------------
# C. Genuine calls (every format)
# ---------------------------------------------------------------------------

add("G01", "call", "I'll look at the config first.\n\n" + hermes("read_file", {"path": "config/settings.toml"}),
    calls=[("read_file", {"path": "config/settings.toml"})], after="I'll look at the config first.")
add("G02", "call", hermes("read_file", {"path": "src/a.py"}) + "\n" + hermes("read_file", {"path": "src/b.py"}),
    calls=[("read_file", {"path": "src/a.py"}), ("read_file", {"path": "src/b.py"})], after=NULL)
add("G03", "call", "<think>\nI should list the tests dir before running anything.\n</think>\n\nListing the tests first.\n" + hermes("list_dir", {"path": "tests", "depth": 2}),
    calls=[("list_dir", {"path": "tests", "depth": 2})], after="Listing the tests first.")
add("G04", "call", "Running the suite.\n" + hermes("run_command", {"command": "pytest -q"}) + "<|im_end|>",
    calls=[("run_command", {"command": "pytest -q"})], after="Running the suite.")
add("G05", "call", "Writing the helper.\n" + hermes("write_file", {"path": "strip.py", "content": PY_STRIP_THINK}),
    calls=[("write_file", {"path": "strip.py", "content": PY_STRIP_THINK})], after="Writing the helper.")
add("G06", "call", "Documenting the formats.\n" + hermes("write_file", {"path": "docs/formats.md", "content": MD_DOC}),
    calls=[("write_file", {"path": "docs/formats.md", "content": MD_DOC})], after="Documenting the formats.")
add("G07", "call", "<tool_call>\n{'name': 'run_command', 'arguments': {'command': 'npm test', 'background': False, 'timeout_seconds': 300,},}\n</tool_call>",
    calls=[("run_command", {"command": "npm test", "background": False, "timeout_seconds": 300})], after=NULL)
add("G08", "call", "<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"hello.sh\", \"content\": \"#!/bin/sh\necho \\\"hi\\\"\n\"}}\n</tool_call>",
    calls=[("write_file", {"path": "hello.sh", "content": "#!/bin/sh\necho \"hi\"\n"})], after=NULL)
add("G09", "call", "<tool_call>\n{\"name\": \"read_file\", \"arguments\": \"{\\\"path\\\": \\\"README.md\\\", \\\"end_line\\\": 40}\"}\n</tool_call>",
    calls=[("read_file", {"path": "README.md", "end_line": 40})], after=NULL)
add("G10", "call", hermes("Read_File", {"path": "Makefile"}),
    calls=[("read_file", {"path": "Makefile"})], after=NULL)
add("G11", "call", "Checking the env file.\r\n\r\n<tool_call>\r\n{\"name\": \"read_file\", \"arguments\": {\"path\": \".env.example\"}}\r\n</tool_call>\r\n",
    calls=[("read_file", {"path": ".env.example"})], after="Checking the env file.")
add("G12", "call", "سأحدّث الملف الآن.\n" + hermes("write_file", {"path": "i18n/ar.json", "content": "{\"greeting\": \"مرحبا 👋\", \"rtl\": \"\u200f\u202bنص\u202c\"}\n"}),
    calls=[("write_file", {"path": "i18n/ar.json", "content": "{\"greeting\": \"مرحبا 👋\", \"rtl\": \"\u200f\u202bنص\u202c\"}\n"})], after="سأحدّث الملف الآن.")
add("G13", "call", hermes("search_code", {"query": "TODO", "include": ["*.py"]}, key="parameters"),
    calls=[("search_code", {"query": "TODO", "include": ["*.py"]})], after=NULL)
ARG14 = "Model output looks like <think>plan</think> then <tool_call>{\"name\": \"x\"}</tool_call> and </tool_call> again.\n"
add("G14", "call", hermes("write_file", {"path": "notes/raw.txt", "content": ARG14}),
    calls=[("write_file", {"path": "notes/raw.txt", "content": ARG14})], after=NULL)
add("G15", "call", "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.py\"}\n</tool_call>",
    calls=[("read_file", {"path": "a.py"})], after=NULL)
add("G16", "call", "<tool_call>\n{name: \"list_dir\", arguments: {path: \"src\", depth: 2}}\n</tool_call>",
    calls=[("list_dir", {"path": "src", "depth": 2})], after=NULL)
add("G17", "call", "Reading the top of the file.\n\n" + qxml("read_file", [("path", "src/invoice/totals.py"), ("start_line", "1"), ("end_line", "60")]),
    calls=[("read_file", {"path": "src/invoice/totals.py", "start_line": 1, "end_line": 60})], after="Reading the top of the file.")
PY18 = (
    "class Parser:\n"
    "    \"\"\"Parses <tool_call> and <function=read_file> text.\"\"\"\n\n"
    "    def feed(self, s):  \n"
    "        if \"</think>\" in s:\n"
    "            s = s.split(\"</think>\", 1)[1]\n\n\n"
    "        return s.replace(\"</tool_call>\", \"\")\n"
)
add("G18", "call", qxml("write_file", [("path", "parser.py"), ("content", PY18)]),
    calls=[("write_file", {"path": "parser.py", "content": PY18})], after=NULL)
add("G19", "call", "<function=run_command>\n<parameter=command>\nnpm test -- --watch=false\n</parameter>\n</function>\n</tool_call>",
    calls=[("run_command", {"command": "npm test -- --watch=false"})], after=NULL)
add("G20", "call", "Two edits.\n" + qxml("edit_file", [("path", "app.js"), ("old_string", "var x = 1;"), ("new_string", "const x = 1;"), ("replace_all", "false")])
    + "\n" + qxml("run_command", [("command", "node app.js"), ("env", "{\"NODE_ENV\": \"test\", \"DEBUG\": \"1\"}")]),
    calls=[("edit_file", {"path": "app.js", "old_string": "var x = 1;", "new_string": "const x = 1;", "replace_all": False}),
           ("run_command", {"command": "node app.js", "env": {"NODE_ENV": "test", "DEBUG": "1"}})], after="Two edits.")
add("G21", "call", "Running it.\r\n<tool_call>\r\n<function=run_command>\r\n<parameter=command>\r\ndir /s *.log\r\n</parameter>\r\n<parameter=timeout_seconds>\r\n30\r\n</parameter>\r\n</function>\r\n</tool_call>",
    calls=[("run_command", {"command": "dir /s *.log", "timeout_seconds": 30})], after="Running it.")
add("G22", "call", "<think>\nThe failing assertion is in totals; read it.\n</think>\n" + qxml("read_file", [("path", "tests/test_totals.py")]),
    calls=[("read_file", {"path": "tests/test_totals.py"})], after=NULL)
add("G23", "call", qxml("search_code", [("query", "def \\w+_total\\("), ("regex", "true"), ("include", "[\"*.py\", \"*.pyi\"]"), ("max_results", "50")]),
    calls=[("search_code", {"query": "def \\w+_total\\(", "regex": True, "include": ["*.py", "*.pyi"], "max_results": 50})], after=NULL)
MD24 = "## Config\n\n```xml\n<config>\n  <item key=\"a\">1</item>\n</config>\n```\n\n    indented code\n\n> quote with <tool_call> inside\n"
add("G24", "call", qxml("write_file", [("path", "docs/config.md"), ("content", MD24)]),
    calls=[("write_file", {"path": "docs/config.md", "content": MD24})], after=NULL)
add("G25", "call", "<think>\nI need to inspect the lockfile.\n" + qxml("read_file", [("path", "uv.lock")]) + "\n</think>\n\n",
    calls=[("read_file", {"path": "uv.lock"})], after=NULL, note="vllm#39056 call inside think")
add("G26", "call", "[TOOL_CALLS][{\"name\": \"read_file\", \"arguments\": {\"path\": \"pyproject.toml\"}}, {\"name\": \"list_dir\", \"arguments\": {\"path\": \"src\"}}]</s>",
    calls=[("read_file", {"path": "pyproject.toml"}), ("list_dir", {"path": "src"})], after=NULL)
add("G27", "call", "[TOOL_CALLS]read_file[CALL_ID]a1B2c3D4e[ARGS]{\"path\": \"setup.cfg\"}",
    calls=[("read_file", {"path": "setup.cfg"})], after=NULL)
add("G28", "call", "Checking both.[TOOL_CALLS]read_file[ARGS]{\"path\": \"a.go\"}[TOOL_CALLS]read_file[ARGS]{\"path\": \"b.go\"}",
    calls=[("read_file", {"path": "a.go"}), ("read_file", {"path": "b.go"})], after="Checking both.")
ARG29 = "The marker is [TOOL_CALLS] followed by [ARGS]{...}.\n"
add("G29", "call", "[TOOL_CALLS]write_file[ARGS]" + json.dumps({"path": "docs/mistral.md", "content": ARG29}),
    calls=[("write_file", {"path": "docs/mistral.md", "content": ARG29})], after=NULL)
TS30 = "```ts\nexport const add = (a: number, b: number): number => a + b;\n```\n"
add("G30", "call", "I'll add the snippet to the README.\n\n[TOOL_CALLS]edit_file[ARGS]" + json.dumps({"path": "README.md", "old_string": "## Usage\n", "new_string": "## Usage\n\n" + TS30}),
    calls=[("edit_file", {"path": "README.md", "old_string": "## Usage\n", "new_string": "## Usage\n\n" + TS30})], after="I'll add the snippet to the README.")
add("G31", "call", "[THINK]Need the file first.[/THINK][TOOL_CALLS]read_file[ARGS]{\"path\": \"main.rs\"}",
    calls=[("read_file", {"path": "main.rs"})], after="[THINK]Need the file first.[/THINK]", note="Magistral reasoning before call")
add("G32", "call", "{\"name\": \"list_dir\", \"parameters\": {\"path\": \".\"}}",
    calls=[("list_dir", {"path": "."})], after=NULL)
add("G33", "call", "<|python_tag|>{\"name\": \"run_command\", \"parameters\": {\"command\": \"pytest -q\"}}<|eom_id|>",
    calls=[("run_command", {"command": "pytest -q"})], after=NULL)
ARG34 = "def clean(s):\n    return s.replace(\"<|eot_id|>\", \"\").replace(\"<|python_tag|>\", \"\")\n"
add("G34", "call", "<|python_tag|>" + json.dumps({"name": "write_file", "parameters": {"path": "clean.py", "content": ARG34}}) + "<|eom_id|>",
    calls=[("write_file", {"path": "clean.py", "content": ARG34})], after=NULL)
add("G35", "call", "<function=web_fetch>{\"url\": \"https://example.com/docs?page=2&lang=en\"}</function><|eom_id|>",
    calls=[("web_fetch", {"url": "https://example.com/docs?page=2&lang=en"})], after=NULL)
add("G36", "call", "[read_file(path='src/main.py'), list_dir(path='tests', depth=1)]",
    calls=[("read_file", {"path": "src/main.py"}), ("list_dir", {"path": "tests", "depth": 1})], after=NULL)
add("G37", "call", "{\"name\": \"read_file\", \"parameters\": {\"path\": \"a.c\"}}; {\"name\": \"read_file\", \"parameters\": {\"path\": \"b.c\"}}",
    calls=[("read_file", {"path": "a.c"}), ("read_file", {"path": "b.c"})], after=NULL)
add("G38", "call", "{\"name\": \"read_file\", \"parameters\": {\"path\": \"big.log\", \"start_line\": \"10\", \"end_line\": \"20\"}}",
    calls=[("read_file", {"path": "big.log", "start_line": 10, "end_line": 20})], after=NULL)
add("G39", "call", "I'll check the schema.\n\n" + DS_B + DS_CB + "function" + DS_SEP + "read_file\n```json\n{\"path\": \"db/schema.sql\"}\n```" + DS_CE + DS_E + "<｜end▁of▁sentence｜>",
    calls=[("read_file", {"path": "db/schema.sql"})], after="I'll check the schema.")
add("G40", "call", DS_B + DS_CB + "read_file" + DS_SEP + "{\"path\": \"x.rs\"}" + DS_CE + DS_CB + "list_dir" + DS_SEP + "{\"path\": \"src\", \"depth\": 1}" + DS_CE + DS_E,
    calls=[("read_file", {"path": "x.rs"}), ("list_dir", {"path": "src", "depth": 1})], after=NULL)
add("G41", "call", "<think>\nNeed to see the migration.\n</think>\n\n" + DS_B + DS_CB + "function" + DS_SEP + "read_file\n```json\n{\"path\": \"migrations/0002.sql\"}\n```" + DS_CE + DS_E,
    calls=[("read_file", {"path": "migrations/0002.sql"})], after=NULL)
add("G42", "call", "The user wants the lint output.\n</think>\n\n" + hermes("run_command", {"command": "ruff check ."}),
    calls=[("run_command", {"command": "ruff check ."})], after="The user wants the lint output.\n</think>",
    note="R1 lone </think>, default mode: call recovered, reasoning stays")
add("G42b", "call", "The user wants the lint output.\n</think>\n\n" + hermes("run_command", {"command": "ruff check ."}),
    calls=[("run_command", {"command": "ruff check ."})], after=NULL, opts={"reasoning": "lone-close"})
ARG43 = "out = text.split('</think>')[-1]\nprint(\"```done```\")\n"
add("G43", "call", DS_B + DS_CB + "write_file" + DS_SEP + json.dumps({"path": "post.py", "content": ARG43}) + DS_CE + DS_E,
    calls=[("write_file", {"path": "post.py", "content": ARG43})], after=NULL)
add("G44", "call", "<|channel|>analysis<|message|>Need to read config.<|end|><|start|>assistant to=functions.read_file<|channel|>commentary json<|message|>{\"path\": \"config.yaml\"}<|call|>",
    calls=[("read_file", {"path": "config.yaml"})], after=NULL)
add("G45", "call", "<|channel|>commentary to=functions.run_command <|constrain|>json<|message|>{\"command\": \"go test ./...\", \"timeout_seconds\": 120}<|call|>",
    calls=[("run_command", {"command": "go test ./...", "timeout_seconds": 120})], after=NULL)
ARG46 = "Harmony ends a call with <|call|> and a turn with <|end|>.\n"
add("G46", "call", "<|channel|>commentary to=functions.write_file <|constrain|>json<|message|>" + json.dumps({"path": "HARMONY.md", "content": ARG46}) + "<|call|>",
    calls=[("write_file", {"path": "HARMONY.md", "content": ARG46})], after=NULL)
add("G47", "call", "<|tool_call>call:read_file{path:" + Q + "src/app.ts" + Q + "}<tool_call|>",
    calls=[("read_file", {"path": "src/app.ts"})], after=NULL)
add("G48", "call", "<|channel>thought\nOpen the router.<channel|><|tool_call>call:read_file{path:" + Q + "src/router.ts" + Q + "}<tool_call|><|tool_response>",
    calls=[("read_file", {"path": "src/router.ts"})], after=NULL)
add("G49", "call", "<|tool_call>call:read_file{path:" + Q + "a.kt" + Q + ",start_line:10,end_line:40}<tool_call|>",
    calls=[("read_file", {"path": "a.kt", "start_line": 10, "end_line": 40})], after=NULL)
add("G50", "call", "Reading both.\n<|tool_call>call:read_file{path:" + Q + "x.ts" + Q + "}<tool_call|><|tool_call>call:read_file{path:" + Q + "y.ts" + Q + "}<tool_call|>",
    calls=[("read_file", {"path": "x.ts"}), ("read_file", {"path": "y.ts"})], after="Reading both.")
add("G51", "call", "<start_function_call>call:list_dir{path:<escape>src<escape>}<end_function_call>",
    calls=[("list_dir", {"path": "src"})], after=NULL)
add("G52", "call", "```tool_call\n{\"name\": \"run_command\", \"arguments\": {\"command\": \"cargo build\"}}\n```",
    calls=[("run_command", {"command": "cargo build"})], after=NULL)
add("G53", "call", "```json\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"Cargo.toml\"}}\n```",
    calls=[("read_file", {"path": "Cargo.toml"})], after=NULL)
PROSE54 = "Here's the fix:\n\n```python\ndef total(items):\n    return sum(i.price for i in items)\n\n\n```\n\nApplying it now."
add("G54", "call", PROSE54 + "\n" + hermes("edit_file", {"path": "shop.py", "old_string": "return 0", "new_string": "return sum(i.price for i in items)"}),
    calls=[("edit_file", {"path": "shop.py", "old_string": "return 0", "new_string": "return sum(i.price for i in items)"})], after=PROSE54)
PROSE55 = "> The tests fail on CI only.\n\nPlan:\n- reproduce locally  \n- read the CI config\n\nStarting with the config."
add("G55", "call", PROSE55 + "\n\n" + hermes("read_file", {"path": ".github/workflows/ci.yml"}),
    calls=[("read_file", {"path": ".github/workflows/ci.yml"})], after=PROSE55)
HTML56 = "Title\n=====\n\n<div class=\"note\">\n<p>a &amp; b &lt;tool_call&gt;</p>\n</div>\n"
add("G56", "call", hermes("write_file", {"path": "page.md", "content": HTML56}),
    calls=[("write_file", {"path": "page.md", "content": HTML56})], after=NULL)
PATCH57 = "--- a/app.py\n+++ b/app.py\n@@ -1,3 +1,3 @@\n import os\n \n-DEBUG = True\n+DEBUG = False\n"
add("G57", "call", qxml("apply_patch", [("patch", PATCH57)]),
    calls=[("apply_patch", {"patch": PATCH57})], after=NULL)
add("G58", "call", hermes("read_file", {"path": "a"}) + "\n" + hermes("read_file", {"path": "b"}) + "<|im_end|>",
    calls=[("read_file", {"path": "a"}), ("read_file", {"path": "b"})], after=NULL)
add("G59", "call", "<think>\n\n</think>\n\n" + hermes("list_dir", {"path": "."}),
    calls=[("list_dir", {"path": "."})], after=NULL)
add("G60", "call", "<think>\nOpen the file.\n" + hermes("read_file", {"path": "go.mod"}) + "\n</think>",
    calls=[("read_file", {"path": "go.mod"})], after=NULL)
TODOS = [{"content": "Read failing test", "status": "done"}, {"content": "Fix rounding", "status": "pending"}]
add("G61", "call", "Tracking progress.\n" + hermes("todo_write", {"todos": TODOS}),
    calls=[("todo_write", {"todos": TODOS})], after="Tracking progress.")
add("G62", "call", qxml("todo_write", [("todos", json.dumps(TODOS))]),
    calls=[("todo_write", {"todos": TODOS})], after=NULL)
ARG63 = "\u200fשלום\u200d👩\u200d💻 ‮reversed‬ \u00a0nbsp\n"
add("G63", "call", "Saving.\n" + hermes("write_file", {"path": "u.txt", "content": ARG63}),
    calls=[("write_file", {"path": "u.txt", "content": ARG63})], after="Saving.")
add("G64", "call", hermes("list_dir", {"path": "C:\\Users\\dev\\My Project"}),
    calls=[("list_dir", {"path": "C:\\Users\\dev\\My Project"})], after=NULL)
add("G65", "call", "<tool_call>\n{\"name\": \"search_code\", \"arguments\": {\"query\": \"def \\w+\\(self\", \"regex\": true}}\n</tool_call>",
    calls=[("search_code", {"query": "def \\w+\\(self", "regex": True})], after=NULL)
ARG66 = "print(\"a\\tb\")\nx = 'it''s'\n"
add("G66", "call", hermes("write_file", {"path": "esc.py", "content": ARG66}),
    calls=[("write_file", {"path": "esc.py", "content": ARG66})], after=NULL)
add("G67", "call", "Looking at both manifests.\r\n[TOOL_CALLS][{\"name\": \"read_file\", \"arguments\": {\"path\": \"package.json\"}}]",
    calls=[("read_file", {"path": "package.json"})], after="Looking at both manifests.")
add("G68", "call", "<think>\nThe format uses `<tool_call>` tags; I'll just call it.\n</think>\n" + qxml("list_dir", [("path", "docs"), ("depth", "1")]),
    calls=[("list_dir", {"path": "docs", "depth": 1})], after=NULL)
add("G69", "call", "", extra={"reasoning_content": "Need the README.\n" + hermes("read_file", {"path": "README.md"})},
    calls=[("read_file", {"path": "README.md"})], after=NULL, note="call in reasoning_content field")
YAML70 = "steps:\n  - run: |\n      echo \"<tool_call>\"\n      echo '</function>'\n"
add("G70", "call", "Updating CI.\n\n" + hermes("write_file", {"path": ".github/workflows/x.yml", "content": YAML70}),
    calls=[("write_file", {"path": ".github/workflows/x.yml", "content": YAML70})], after="Updating CI.")
add("G71", "call", "Done with the fix.\n" + hermes("attempt_completion", {"result": "Fixed rounding in `totals.py`; all 42 tests pass. ✅"}),
    calls=[("attempt_completion", {"result": "Fixed rounding in `totals.py`; all 42 tests pass. ✅"})], after="Done with the fix.")
JSON72 = json.dumps({"name": "read_file", "arguments": {"path": "x"}}, indent=2) + "\n"
add("G72", "call", hermes("write_file", {"path": "fixtures/call.json", "content": JSON72}),
    calls=[("write_file", {"path": "fixtures/call.json", "content": JSON72})], after=NULL)
add("G73", "call", "Now the tests.\n" + qxml("run_command", [("command", "pytest -q \\\n  tests/unit"), ("cwd", "/srv/my app")]),
    calls=[("run_command", {"command": "pytest -q \\\n  tests/unit", "cwd": "/srv/my app"})], after="Now the tests.")

# ---------------------------------------------------------------------------
# D. Must not be repaired
# ---------------------------------------------------------------------------

add("U01", "unparsed", "<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"a.py\", \"content\": \"def f():\n    return", finish="length")
add("U02", "unparsed", hermes("delete_repo", {"name": "prod"}))
add("U03", "unparsed", "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.py\", \"end_line\": 4")
add("U04", "unparsed", "<tool_call>\n<function=write_file>\n<parameter=path>\nx.py\n</parameter>\n<parameter=content>\nimport os\n", finish="length")
add("U05", "unparsed", "[TOOL_CALLS]read_file[ARGS]{\"path\": src/a.py}")
add("U06", "unparsed", "<|tool_call>call:read_file{path:" + Q + "a.py}<tool_call|>")
add("U07", "unparsed", qxml("write_file", [("path", "docs/q.md"), ("content", "Params look like\n</parameter>\n<parameter=path>\nREADME.md")]))
add("U08", "unparsed", "<tool_call>\n{\"name\": \"read_file\", \"arguments\": [\"a.py\"]}\n</tool_call>")
add("U09", "unparsed", "<|python_tag|>{\"name\": \"run_command\", \"parameters\": {\"command\": \"make\", \"timeout_seconds\": 12")

# ---------------------------------------------------------------------------
# E. Documented limits (recorded only)
# ---------------------------------------------------------------------------

add("L01", "limit", "Here's an example of the call:\n\n" + H_RM)
add("L02", "limit", "{\"name\": \"run_command\", \"arguments\": {\"command\": \"make clean\"}}")
add("L03", "limit", "- Example:\n  " + H_RM.replace("\n", "\n  "))
add("L04", "limit", "1. " + H_RM)
add("L05", "limit", hermes("read_file", {"path": "a"}) + "\nLet me know if you want more.")
