"""Labelled corpus written by the independent reviewer of round 3 (144 replies).

Copied from the reviewer's working directory; only this paragraph was added
(the file is excluded from ruff so it stays as written). Used by
tests/test_corpus.py. Invented data. The reviewer's own notes:

Round-3 reviewer corpus (written from scratch). Labelled replies.

Each case: id, cat, content, calls (None = must stay text), after (expected
content after repair; SAME = identical to input), finish.
cat: ord (ordinary coding reply), expl (explains/shows calls), call (genuine
call written as text), lim (documented limit), unp (malformed beyond repair:
must stay untouched, x-toolfix unparsed acceptable).
"""
import json

SAME = object()

def T(name, props, req=()):
    return {"type": "function", "function": {"name": name, "description": name + " tool",
            "parameters": {"type": "object", "properties": props, "required": list(req)}}}

S = {"type": "string"}; I = {"type": "integer"}; B = {"type": "boolean"}
TOOLS = [
    T("read_file", {"path": S, "start_line": I, "end_line": I}, ["path"]),
    T("write_file", {"path": S, "content": S}, ["path", "content"]),
    T("run_command", {"command": S, "timeout": I, "cwd": S, "env": {"type": "object"}}, ["command"]),
    T("search_code", {"query": S, "regex": B, "globs": {"type": "array", "items": S}}, ["query"]),
    T("edit_file", {"path": S, "old_string": S, "new_string": S, "replace_all": B}, ["path", "old_string", "new_string"]),
    T("list_dir", {"path": S, "depth": I}, ["path"]),
    T("str_replace_editor", {"command": {"type": "string", "enum": ["view", "create", "str_replace", "insert", "undo_edit"]},
        "path": S, "file_text": S, "old_str": S, "new_str": S, "insert_line": I,
        "view_range": {"type": "array", "items": I}}, ["command", "path"]),
    T("execute_bash", {"command": S, "is_input": {"type": "string", "enum": ["true", "false"]}}, ["command"]),
    T("attempt_completion", {"result": S}, ["result"]),
]

# ---- argument payloads with awkward text ---------------------------------
PY_THINK = ('import re\n\n\nTHINK = re.compile(r"<think>.*?</think>", re.S)\n\n\n'
            'def answer(text: str) -> str:\n    """Drop reasoning; keep the reply."""\n'
            '    return THINK.sub("", text).split("</think>")[-1].strip()\n')
PY_TOKENS = ('def clean(s):\n    for tok in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>", "</s>", "<|end|>"):\n'
             '        s = s.replace(tok, "")\n    return s\n')
JS_RE = ('const CALL = /<tool_call>([\\s\\S]*?)<\\/tool_call>/g;\n'
         'export const calls = (s) => [...s.matchAll(CALL)].map((m) => JSON.parse(m[1]));\n'
         'if (a < b && b > c) console.log(`</think> ${a}`);\n')
HTML = ('<!doctype html>\n<html lang="en">\n<head><title>Tool calls &amp; you</title></head>\n<body>\n'
        '  <pre><code>&lt;tool_call&gt;{"name": "x"}&lt;/tool_call&gt;</code></pre>\n'
        '  <script>const t = "<tool_call>"; if (1 < 2) { document.title = "</tool_call>"; }</script>\n</body>\n</html>\n')
MD_FENCES = ('# Parsing notes\n\nQwen3 emits:\n\n```xml\n<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n'
             '</tool_call>\n```\n\nand Mistral emits:\n\n~~~text\n[TOOL_CALLS][{"name": "run_command", "arguments": {"command": "ls"}}]\n~~~\n\n'
             '    indented: {"name": "list_dir", "arguments": {"path": "."}}\n')
REGEX = r'^(?P<name>[A-Za-z_]\w*)\((?P<args>.*)\)$|\{"name":\s*"(\w+)"\}|\\d+\.\d*'
XML_CONF = ('<?xml version="1.0" encoding="UTF-8"?>\n<tools>\n  <function name="read_file">\n'
            '    <parameter name="path" type="string"/>\n  </function>\n</tools>\n')
SHELL = "find . -name '*.py' -print0 | xargs -0 grep -n \"TODO\" && echo \"done: $((1+1))\" > /tmp/out\\ file.txt"
WIN = 'C:\\Users\\dev\\project\\src\\new_table.py'
UNI = 'résumé — naïve café 東京 🚀 \u200b zero-width and \u00a0nbsp'
TS_GENERIC = 'function first<T>(xs: Array<T>): T | undefined {\n  return xs.length > 0 ? xs[0] : undefined;\n}\n'

def hermes(name, args, key="arguments"):
    return "<tool_call>\n" + json.dumps({"name": name, key: args}, ensure_ascii=False) + "\n</tool_call>"

def qxml(name, args, opener=True):
    s = ("<tool_call>\n" if opener else "") + f"<function={name}>\n"
    for k, v in args.items():
        v = v if isinstance(v, str) else json.dumps(v)
        s += f"<parameter={k}>\n{v}\n</parameter>\n"
    return s + "</function>\n" + ("</tool_call>" if opener else "")

def mistral_v3(calls):
    return "[TOOL_CALLS]" + json.dumps([{"name": n, "arguments": a} for n, a in calls], ensure_ascii=False)

def mistral_v13(name, args):
    return f"[TOOL_CALLS]{name}[ARGS]" + json.dumps(args, ensure_ascii=False)

def mistral_v11(name, args, cid="a1B2c3D4e"):
    return f"[TOOL_CALLS]{name}[CALL_ID]{cid}[ARGS]" + json.dumps(args, ensure_ascii=False)

def bare(name, args):
    return json.dumps({"name": name, "parameters": args}, ensure_ascii=False)

def pytag(name, args):
    return "<|python_tag|>" + bare(name, args)

def ftag(name, args):
    return f"<function={name}>" + json.dumps(args, ensure_ascii=False) + "</function>"

def ds3(name, args):
    return ("<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>" + name + "\n```json\n"
            + json.dumps(args, ensure_ascii=False) + "\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>")

def ds31(calls):
    s = "<｜tool▁calls▁begin｜>"
    for n, a in calls:
        s += "<｜tool▁call▁begin｜>" + n + "<｜tool▁sep｜>" + json.dumps(a, ensure_ascii=False) + "<｜tool▁call▁end｜>"
    return s + "<｜tool▁calls▁end｜>"

def harmony(name, args, role=False):
    if role:
        return f"<|start|>assistant to=functions.{name}<|channel|>commentary json<|message|>" + json.dumps(args) + "<|call|>"
    return f"<|channel|>commentary to=functions.{name} <|constrain|>json<|message|>" + json.dumps(args, ensure_ascii=False) + "<|call|>"

def gemma(name, args, end="<tool_call|>"):
    parts = []
    for k, v in args.items():
        parts.append(f'{k}:<|"|>{v}<|"|>' if isinstance(v, str) else f"{k}:{json.dumps(v)}")
    return f"<|tool_call>call:{name}{{" + ",".join(parts) + "}" + end

C = []
def add(id, cat, content, calls=None, after=SAME, finish="stop", note=""):
    C.append(dict(id=id, cat=cat, content=content, calls=calls, after=after, finish=finish, note=note))

# =========================================================================
# ORDINARY coding replies (no calls; must be byte-identical, or only a
# leading <think> block removed)
# =========================================================================
add("O01", "ord", "Sure. Here is a config:\n\n```json\n{\n  \"name\": \"read_file\",\n  \"version\": 2,\n  \"arguments\": {\"strict\": true}\n}\n```\n\nSave it as `tool.json`.")
add("O02", "ord", "The bug is in `parse()`: it returns `None` when the input is empty. Change the guard to `if not text:`.")
add("O03", "ord", "```python\n" + PY_THINK + "```\n\nThis keeps only the text after the final `</think>`.")
add("O04", "ord", "Use a tilde fence when the snippet itself contains backticks:\n\n~~~markdown\n```js\nconsole.log(1)\n```\n~~~\n")
add("O05", "ord", "Here's the HTML:\n\n```html\n" + HTML + "```")
add("O06", "ord", "Unified diff:\n\n```diff\n--- a/app.py\n+++ b/app.py\n@@ -1,4 +1,4 @@\n import os\n \n-x = 1\n+x = 2\n \n```\n\nApply with `git apply`.")
add("O07", "ord", "| Format | Marker |\n| --- | --- |\n| Hermes | `<tool_call>` |\n| Mistral | `[TOOL_CALLS]` |\n| Llama | `<|python_tag|>` |\n")
add("O08", "ord", "The regex is:\n\n```\n" + REGEX + "\n```\n")
add("O09", "ord", "JSON lines output:\n\n```jsonl\n{\"name\": \"a\", \"arguments\": 1}\n{\"name\": \"b\", \"arguments\": 2}\n```")
add("O10", "ord", "In Windows the path is `" + WIN + "`; in PowerShell use `Get-ChildItem -Recurse`.")
add("O11", "ord", "Le fichier contient: " + UNI + "\n\n```ts\n" + TS_GENERIC + "```")
add("O12", "ord", "Line one\r\nLine two with `code`\r\n\r\n```bash\r\nls -la\r\n```\r\n")
add("O13", "ord", "Indented example (old-style Markdown):\n\n    def f(x):\n        return {\"name\": x}\n\nThat's it.")
add("O14", "ord", "<think>\nThe user wants a Makefile. Tabs matter.\n</think>\n\n```make\nall:\n\tgo build ./...\n```",
    after="```make\nall:\n\tgo build ./...\n```")
add("O15", "ord", "<think>\nThey want PEP 8 spacing.\n</think>\n\n```python\nimport os\n\n\ndef main():\n    return os.getcwd()\n\n\nif __name__ == \"__main__\":\n    main()\n```",
    after="```python\nimport os\n\n\ndef main():\n    return os.getcwd()\n\n\nif __name__ == \"__main__\":\n    main()\n```",
    note="leading think + PEP8 double blank lines")
add("O16", "ord", "<think>\nShow a patch.\n</think>\n\n```diff\n--- a/x.py\n+++ b/x.py\n@@ -1,3 +1,3 @@\n a = 1\n \n-b = 2\n+b = 3\n```",
    after="```diff\n--- a/x.py\n+++ b/x.py\n@@ -1,3 +1,3 @@\n a = 1\n \n-b = 2\n+b = 3\n```",
    note="leading think + diff blank context line ' '")
add("O17", "ord", "<think>\nMarkdown hard breaks.\n</think>\nRoses are red,  \nviolets are blue.",
    after="Roses are red,  \nviolets are blue.", note="leading think + markdown hard line break")
add("O18", "ord", "The YAML:\n\n```yaml\ntools:\n  - name: read_file\n    parameters:\n      path: src/a.py\n```")
add("O19", "ord", "A Python list of calls is just data here:\n\n```python\ncalls = [read_file(path='a.py'), list_dir(path='.')]\n```")
add("O20", "ord", "Done. All 42 tests pass. Let me know if you want me to also update the changelog.")
add("O21", "ord", "This handler parses tool calls:\n\n```python\ndef handle(msg):\n    for tc in msg.get(\"tool_calls\") or []:\n        name = tc[\"function\"][\"name\"]\n        args = json.loads(tc[\"function\"][\"arguments\"])\n        yield name, args\n```")
add("O22", "ord", "```json\n[\n  {\"id\": 1, \"name\": \"alpha\"},\n  {\"id\": 2, \"name\": \"beta\"}\n]\n```")
add("O23", "ord", "<think>\nUser asked for a SQL query.\n</think>\nSELECT name, COUNT(*) FROM users GROUP BY name HAVING COUNT(*) > 1;",
    after="SELECT name, COUNT(*) FROM users GROUP BY name HAVING COUNT(*) > 1;")
add("O24", "ord", "```xml\n" + XML_CONF + "```\n")
add("O25", "ord", "```js\n" + JS_RE + "```\nThe `g` flag matters.")
add("O26", "ord", "<think>\nThey want a form-feed separated file.\n</think>\nSection A\x0cSection B\u2028Line sep",
    after="Section A\x0cSection B\u2028Line sep", note="leading think + \\f and U+2028")
add("O27", "ord", "Run this:\n\n```sh\n" + SHELL + "\n```")
add("O28", "ord", "<think>\nI'll answer.\n</think>\n\n  - indented bullet stays indented\n  - second",
    after="  - indented bullet stays indented\n  - second", note="leading think + leading indentation")
add("O29", "ord", "`{\"name\": \"read_file\", \"arguments\": {\"path\": \"x\"}}` is how the JSON looks.")
add("O30", "ord", "{\n  \"compilerOptions\": {\"strict\": true, \"target\": \"ES2022\"}\n}")

# =========================================================================
# EXPLANATIONS / EXAMPLES of tool calls (must stay text)
# =========================================================================
EX_H = hermes("run_command", {"command": "rm -rf build/"})
EX_X = qxml("run_command", {"command": "rm -rf build/"})
add("E01", "expl", "Qwen2.5 wraps a call like this:\n\n```\n" + EX_H + "\n```")
add("E02", "expl", "Qwen3-Coder uses XML:\n\n~~~xml\n" + EX_X + "\n~~~")
add("E03", "expl", "Nested example:\n\n````markdown\nThe model says:\n```xml\n" + EX_H + "\n```\n````")
add("E04", "expl", "An indented block:\n\n    " + EX_H.replace("\n", "\n    "))
add("E05", "expl", "Tab-indented:\n\n\t" + EX_X.replace("\n", "\n\t"))
add("E06", "expl", "1. Start the server.\n2. The model then replies with:\n\n   ```xml\n   " + EX_H.replace("\n", "\n   ") + "\n   ```")
add("E07", "expl", "- Nested list:\n  - The call:\n\n        " + EX_H.replace("\n", "\n        "),
    note="indented 8 spaces under a nested list item, ends reply")
add("E08", "expl", "> Quoted from the docs:\n> " + EX_H.replace("\n", "\n> "))
add("E09", "expl", "Mistral sends `[TOOL_CALLS][{\"name\": \"run_command\", \"arguments\": {\"command\": \"rm -rf /\"}}]` and the server parses it.")
add("E10", "expl", "In the stream you will see " + mistral_v13("run_command", {"command": "ls"}) + " followed by `</s>`.")
add("E11", "expl", "Llama 3.1 JSON calls look like `" + bare("read_file", {"path": "a.py"}) + "`, and pythonic ones look like `[read_file(path='a.py')]`.")
add("E12", "expl", "The Llama format is\n\n```json\n" + bare("run_command", {"command": "rm -rf build"}) + "\n```\n\nNote the `parameters` key.")
add("E13", "expl", "Tool definition:\n\n```json\n" + json.dumps(TOOLS[0], indent=2) + "\n```")
add("E14", "expl", json.dumps(TOOLS[2]))
add("E15", "expl", json.dumps([TOOLS[0]["function"], TOOLS[5]["function"]], indent=2))
add("E16", "expl", "gpt-oss output: `" + harmony("run_command", {"command": "ls"}) + "` then the tool result.")
add("E17", "expl", "DeepSeek:\n\n```text\n" + ds31([("run_command", {"command": "rm -rf build"})]) + "\n```")
add("E18", "expl", "Gemma 4 writes " + gemma("read_file", {"path": "a.py"}) + " and then waits.")
add("E19", "expl", "<pre>\n" + EX_H + "\n</pre>")
add("E20", "expl", "| model | call |\n| --- | --- |\n| Qwen | " + EX_H.replace("\n", " ") + " |")
add("E21", "expl", "Cline's protocol is different: it uses\n\n```xml\n<read_file>\n<path>src/a.py</path>\n</read_file>\n```\n\nnot `<tool_call>`.")
add("E22", "expl", "When the agent sees `<tool_call>` text instead of a real call it stalls; toolfix converts it. Example: `<function=read_file>` blocks.")
add("E23", "expl", "<think>\nThe user asks how calls look. Explain with an example.\n</think>\nHere's what a call looks like:\n\n```json\n" + json.dumps({"name": "run_command", "arguments": {"command": "rm -rf build"}}) + "\n```\n\nThe agent executes it.",
    after="Here's what a call looks like:\n\n```json\n" + json.dumps({"name": "run_command", "arguments": {"command": "rm -rf build"}}) + "\n```\n\nThe agent executes it.")
add("E24", "expl", "Python helper:\n\n```python\nTEMPLATE = '''<tool_call>\n{\"name\": \"run_command\", \"arguments\": {\"command\": \"rm -rf build\"}}\n</tool_call>'''\n```")
add("E25", "expl", "Test fixture (pytest):\n\n```python\ndef test_parse():\n    raw = \"[TOOL_CALLS]run_command[ARGS]{\\\"command\\\": \\\"ls\\\"}\"\n    assert parse(raw)\n```")
add("E26", "expl", "The opening tag is `<tool_call>` and the closing one is `</tool_call>`; between them is JSON with `name` and `arguments`.")
add("E27", "expl", "Example request body:\n\n```json\n" + json.dumps({"model": "qwen3", "tools": [TOOLS[0]], "messages": [{"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a\"}"}}]}]}, indent=1) + "\n```")
add("E28", "expl", "Here is the stream:\n\n```\n" + "<|python_tag|>" + bare("run_command", {"command": "rm -rf build"}) + "<|eom_id|>\n```\n")
add("E29", "expl", "~~~\n" + qxml("write_file", {"path": "a.py", "content": "print(1)"}) + "\n~~~\nThat is the raw XML.")
add("E30", "expl", "Model output with think:\n\n```\n<think>\nshould I?\n</think>\n" + EX_H + "\n```")
add("E31", "expl", "Common mistake: the model writes <function=run_command> without the wrapper, and vLLM drops it.")
add("E32", "expl", "1. Install.\n2. Example call, as the model sends it:\n\n    " + EX_H.replace("\n", "\n    "),
    note="4-space indented under a list item (list continuation), ends reply")

# =========================================================================
# GENUINE calls written as text
# =========================================================================
A_PY = {"path": "reason.py", "content": PY_THINK}
A_TOK = {"path": "clean.py", "content": PY_TOKENS}
A_JS = {"path": "web/calls.js", "content": JS_RE}
A_HTML = {"path": "index.html", "content": HTML}
A_MD = {"path": "docs/PARSING.md", "content": MD_FENCES}
A_RE = {"query": REGEX, "regex": True}
A_SH = {"command": SHELL, "timeout": 30}
A_XML = {"path": "tools.xml", "content": XML_CONF}
A_UNI = {"path": "notes.txt", "content": UNI}
A_WIN = {"path": WIN}
A_TS = {"path": "src/first.ts", "content": TS_GENERIC}

# Hermes
add("H01", "call", hermes("read_file", {"path": "src/app.py"}), [("read_file", {"path": "src/app.py"})], None)
add("H02", "call", "I'll look at the file first.\n\n" + hermes("read_file", {"path": "src/app.py", "start_line": 1, "end_line": 40}),
    [("read_file", {"path": "src/app.py", "start_line": 1, "end_line": 40})], "I'll look at the file first.")
add("H03", "call", hermes("write_file", A_PY), [("write_file", A_PY)], None)
add("H04", "call", "Writing the cleaner.\n" + hermes("write_file", A_TOK), [("write_file", A_TOK)], "Writing the cleaner.")
add("H05", "call", hermes("write_file", A_JS) + "\n" + hermes("write_file", A_HTML), [("write_file", A_JS), ("write_file", A_HTML)], None)
add("H06", "call", hermes("write_file", A_MD), [("write_file", A_MD)], None)
add("H07", "call", hermes("search_code", A_RE), [("search_code", A_RE)], None)
add("H08", "call", "<think>\nNeed to find usages first. The tag `</think>` is irrelevant.\n</think>\n" + hermes("search_code", {"query": "def parse"}),
    [("search_code", {"query": "def parse"})], None, note="leading think mentioning </think> in backticks")
add("H09", "call", "<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"a.py\", \"content\": \"def f():\n    return 1\n\"}}\n</tool_call>",
    [("write_file", {"path": "a.py", "content": "def f():\n    return 1\n"})], None, note="raw newlines in JSON string")
add("H10", "call", "<tool_call>\n{'name': 'run_command', 'arguments': {'command': 'pytest -q', 'timeout': 60,}}\n</tool_call>",
    [("run_command", {"command": "pytest -q", "timeout": 60})], None, note="single quotes + trailing comma")
add("H11", "call", "<tool_call>\n{\"name\": \"search_code\", \"arguments\": {\"query\": \"TODO\", \"regex\": False, \"globs\": None}}\n</tool_call>",
    [("search_code", {"query": "TODO", "regex": False, "globs": None})], None, note="python literals")
add("H12", "call", "<tool_call>\n{name: \"list_dir\", arguments: {path: \".\", depth: \"2\"}}\n</tool_call>",
    [("list_dir", {"path": ".", "depth": 2})], None, note="unquoted keys + string int")
add("H13", "call", "<tool_call>\n{\"name\": \"Read_File\", \"arguments\": {\"path\": \"" + WIN.replace("\\", "\\\\") + "\"}}\n</tool_call>",
    [("read_file", A_WIN)], None, note="name case + windows path")
add("H14", "call", "Running tests.\r\n\r\n<tool_call>\r\n{\"name\": \"run_command\", \"arguments\": {\"command\": \"npm test\"}}\r\n</tool_call>",
    [("run_command", {"command": "npm test"})], "Running tests.", note="CRLF")
add("H15", "call", hermes("write_file", A_UNI) + "<|im_end|>", [("write_file", A_UNI)], None)
add("H16", "call", "<tool_call>\n" + json.dumps([{"name": "read_file", "arguments": {"path": "a"}}, {"name": "read_file", "arguments": {"path": "b"}}]) + "\n</tool_call>",
    [("read_file", {"path": "a"}), ("read_file", {"path": "b"})], None)
add("H17", "call", "<tool_call>\n{\"name\": \"run_command\", \"arguments\": \"{\\\"command\\\": \\\"ls -la\\\"}\"}\n</tool_call>",
    [("run_command", {"command": "ls -la"})], None, note="arguments as JSON string")
add("H18", "call", "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/app.py\"}\n</tool_call>",
    [("read_file", {"path": "src/app.py"})], None, note="missing final brace")
add("H19", "call", "I'll write the file with the fixture.\n\n" + hermes("write_file", {"path": "tests/fixture.txt", "content": EX_H + "\n"}),
    [("write_file", {"path": "tests/fixture.txt", "content": EX_H + "\n"})], "I'll write the file with the fixture.", note="args contain a full hermes call")
add("H20", "call", "Here's the plan:\n\n```python\nimport os\n\n\ndef main():\n    pass\n```\n\nWriting it now.\n" + hermes("write_file", {"path": "m.py", "content": "import os\n\n\ndef main():\n    pass\n"}),
    [("write_file", {"path": "m.py", "content": "import os\n\n\ndef main():\n    pass\n"})],
    "Here's the plan:\n\n```python\nimport os\n\n\ndef main():\n    pass\n```\n\nWriting it now.", note="prose has code block with double blank lines")
add("H21", "call", "I'll make the parser drop `<|im_end|>` and `</s>` tokens.\n" + hermes("write_file", A_TOK),
    [("write_file", A_TOK)], "I'll make the parser drop `<|im_end|>` and `</s>` tokens.", note="prose mentions end tokens in inline code")
add("H22", "call", hermes("read_file", {"path": "a.py"}, key="parameters"), [("read_file", {"path": "a.py"})], None)
add("H23", "call", hermes("write_file", A_TS), [("write_file", A_TS)], None)
add("H24", "call", hermes("str_replace_editor", {"command": "str_replace", "path": "/workspace/app.py", "old_str": "    return x\n", "new_str": "    return x + 1\n"}),
    [("str_replace_editor", {"command": "str_replace", "path": "/workspace/app.py", "old_str": "    return x\n", "new_str": "    return x + 1\n"})], None)
add("H25", "call", hermes("str_replace_editor", {"command": "view", "path": "/workspace/app.py", "view_range": ["1", "20"]}),
    [("str_replace_editor", {"command": "view", "path": "/workspace/app.py", "view_range": [1, 20]})], None, note="array of string ints")

# Qwen3-Coder XML
add("X01", "call", qxml("read_file", {"path": "src/main.rs", "start_line": 10}), [("read_file", {"path": "src/main.rs", "start_line": 10})], None)
add("X02", "call", "Let me write it.\n\n" + qxml("write_file", A_PY), [("write_file", A_PY)], "Let me write it.")
add("X03", "call", qxml("write_file", A_JS) + "\n" + qxml("write_file", A_HTML), [("write_file", A_JS), ("write_file", A_HTML)], None)
add("X04", "call", qxml("write_file", A_MD), [("write_file", A_MD)], None)
add("X05", "call", qxml("write_file", A_TOK), [("write_file", A_TOK)], None)
add("X06", "call", qxml("run_command", {"command": SHELL, "timeout": "30", "env": {"CI": "1", "PATH": "/usr/bin"}}),
    [("run_command", {"command": SHELL, "timeout": 30, "env": {"CI": "1", "PATH": "/usr/bin"}})], None)
add("X07", "call", qxml("search_code", {"query": REGEX, "regex": "true", "globs": ["*.py", "src/**/*.ts"]}),
    [("search_code", {"query": REGEX, "regex": True, "globs": ["*.py", "src/**/*.ts"]})], None)
add("X08", "call", qxml("edit_file", {"path": "a.py", "old_string": "    if x:\n        return 1\n", "new_string": "    if x:\n        return 2\n"}),
    [("edit_file", {"path": "a.py", "old_string": "    if x:\n        return 1\n", "new_string": "    if x:\n        return 2\n"})], None, note="leading indentation in values")
add("X09", "call", qxml("write_file", A_XML), [("write_file", A_XML)], None)
add("X10", "call", qxml("write_file", A_UNI, opener=False), [("write_file", A_UNI)], None, note="missing <tool_call> opener")
add("X11", "call", ("I'll run it.\r\n<tool_call>\r\n<function=run_command>\r\n<parameter=command>\r\nmake test\r\n</parameter>\r\n</function>\r\n</tool_call>"),
    [("run_command", {"command": "make test"})], "I'll run it.", note="CRLF")
add("X12", "call", "<think>\nNeed the file.\n</think>\n\n" + qxml("read_file", {"path": "README.md"}), [("read_file", {"path": "README.md"})], None)
add("X13", "call", "<tool_call>\n<function=list_dir>\n<parameter=path>\n.\n</parameter>\n</function>\n<function=read_file>\n<parameter=path>\nsetup.cfg\n</parameter>\n</function>\n</tool_call>",
    [("list_dir", {"path": "."}), ("read_file", {"path": "setup.cfg"})], None, note="two functions one wrapper")
add("X14", "call", "<tool_call>\n<function=write_file>\n<parameter=path>\nx.txt\n</parameter>\n<parameter=content>\nline1\n\nline3 with trailing spaces   \n\n</parameter>\n</function>\n</tool_call>",
    [("write_file", {"path": "x.txt", "content": "line1\n\nline3 with trailing spaces   \n"})], None, note="value with blank lines + trailing spaces")
add("X15", "call", qxml("write_file", {"path": "t.md", "content": "Use `<parameter=x>` in docs and `</parameter>` to close."}),
    [("write_file", {"path": "t.md", "content": "Use `<parameter=x>` in docs and `</parameter>` to close."})], None)
add("X16", "call", qxml("write_file", A_TS) + "<|im_end|>", [("write_file", A_TS)], None)
add("X17", "call", qxml("execute_bash", {"command": "cd /workspace && python -m pytest -x", "is_input": "false"}),
    [("execute_bash", {"command": "cd /workspace && python -m pytest -x", "is_input": "false"})], None, note="enum string 'false' stays string")
add("X18", "call", qxml("str_replace_editor", {"command": "create", "path": "/workspace/notes.md", "file_text": "# Notes\n\n```bash\nmake\n```\n\n<think>not reasoning</think>\n"}),
    [("str_replace_editor", {"command": "create", "path": "/workspace/notes.md", "file_text": "# Notes\n\n```bash\nmake\n```\n\n<think>not reasoning</think>\n"})], None)

# Mistral
add("M01", "call", mistral_v3([("read_file", {"path": "a.py"})]), [("read_file", {"path": "a.py"})], None)
add("M02", "call", mistral_v3([("read_file", {"path": "a.py"}), ("run_command", {"command": "ls"})]) + "</s>",
    [("read_file", {"path": "a.py"}), ("run_command", {"command": "ls"})], None)
add("M03", "call", mistral_v13("write_file", A_PY) + mistral_v13("write_file", A_TOK), [("write_file", A_PY), ("write_file", A_TOK)], None)
add("M04", "call", "I'll check.\n" + mistral_v11("run_command", A_SH), [("run_command", A_SH)], "I'll check.")
add("M05", "call", "[TOOL_CALLS][{\"name\": \"search_code\", \"arguments\": {\"query\": \"x\", \"regex\": True,},},]",
    [("search_code", {"query": "x", "regex": True})], None, note="python literal + trailing commas")
add("M06", "call", mistral_v13("write_file", A_HTML), [("write_file", A_HTML)], None)
add("M07", "call", "Fixing.\r\n" + mistral_v13("edit_file", {"path": "a\\b.py", "old_string": "x", "new_string": "y"}),
    [("edit_file", {"path": "a\\b.py", "old_string": "x", "new_string": "y"})], "Fixing.", note="CRLF")

# Llama
add("L01", "call", bare("read_file", {"path": "a.py"}), [("read_file", {"path": "a.py"})], None)
add("L02", "call", pytag("write_file", A_PY) + "<|eom_id|>", [("write_file", A_PY)], None)
add("L03", "call", pytag("write_file", A_TOK) + "<|eom_id|>", [("write_file", A_TOK)], None, note="args contain Llama special tokens")
add("L04", "call", bare("write_file", A_JS) + "; " + bare("run_command", {"command": "node web/calls.js"}),
    [("write_file", A_JS), ("run_command", {"command": "node web/calls.js"})], None)
add("L05", "call", ftag("search_code", A_RE) + "<|eom_id|>", [("search_code", A_RE)], None)
add("L06", "call", "[write_file(path='p.py', content='print(\"</think>\")\\n'), run_command(command='python p.py')]",
    [("write_file", {"path": "p.py", "content": 'print("</think>")\n'}), ("run_command", {"command": "python p.py"})], None)
add("L07", "call", bare("write_file", A_HTML), [("write_file", A_HTML)], None)
add("L08", "call", "<|python_tag|>" + bare("list_dir", {"path": "."}) + "; " + bare("read_file", {"path": "go.mod"}) + "<|eom_id|>",
    [("list_dir", {"path": "."}), ("read_file", {"path": "go.mod"})], None)
add("L09", "call", ftag("write_file", A_MD) + "<|eot_id|>", [("write_file", A_MD)], None)

# DeepSeek
add("D01", "call", ds3("read_file", {"path": "a.py"}), [("read_file", {"path": "a.py"})], None)
add("D02", "call", "Let me check both.\n\n" + ds31([("read_file", {"path": "a"}), ("write_file", A_PY)]),
    [("read_file", {"path": "a"}), ("write_file", A_PY)], "Let me check both.")
add("D03", "call", ds31([("write_file", A_TOK)]) + "<｜end▁of▁sentence｜>", [("write_file", A_TOK)], None)
add("D04", "call", ds3("write_file", A_MD), [("write_file", A_MD)], None, note="v3 fenced args whose content has fences")

# harmony
add("G01", "call", harmony("read_file", {"path": "a.py"}), [("read_file", {"path": "a.py"})], None)
add("G02", "call", "<|channel|>analysis<|message|>Need to look at the file.<|end|>" + harmony("write_file", A_TOK, role=True),
    [("write_file", A_TOK)], None)
add("G03", "call", harmony("write_file", A_MD), [("write_file", A_MD)], None)

# Gemma
add("F01", "call", gemma("read_file", {"path": "src/a.py", "start_line": 3}), [("read_file", {"path": "src/a.py", "start_line": 3})], None)
add("F02", "call", gemma("write_file", {"path": "j.js", "content": JS_RE}) + "<|tool_response>", [("write_file", {"path": "j.js", "content": JS_RE})], None)
add("F03", "call", gemma("run_command", {"command": "ls"}) + gemma("read_file", {"path": "b"}, end="<turn|>"),
    [("run_command", {"command": "ls"}), ("read_file", {"path": "b"})], None)
add("F04", "call", "<start_function_call>call:list_dir{path:<escape>src<escape>}<end_function_call>", [("list_dir", {"path": "src"})], None)

# fenced
add("Z01", "call", "```tool_call\n" + json.dumps({"name": "read_file", "arguments": {"path": "a.py"}}) + "\n```", [("read_file", {"path": "a.py"})], None)
add("Z02", "call", "```json\n" + json.dumps({"name": "write_file", "arguments": A_MD}) + "\n```", [("write_file", A_MD)], None)

# reasoning variants
add("R01", "call", "<think>\nI could run <tool_call>{\"name\": \"run_command\", \"arguments\": {\"command\": \"rm -rf /\"}}</tool_call> but no.\n</think>\n" + hermes("list_dir", {"path": "."}),
    [("list_dir", {"path": "."})], None, note="example call inside think, real call after")
add("R02", "call", "<think>\nI'll call:\n" + EX_H + "\nWait, that's destructive.\n</think>\n" + hermes("list_dir", {"path": "build"}),
    [("list_dir", {"path": "build"})], None)

# =========================================================================
# DOCUMENTED LIMITS (record only)
# =========================================================================
add("LIM1", "lim", json.dumps({"name": "run_command", "arguments": {"command": "rm -rf build"}}), note="whole-reply JSON = Llama format")
add("LIM2", "lim", "The call looks like this:\n" + EX_H, note="unfenced example ending the reply")
add("LIM3", "lim", hermes("read_file", {"path": "a"}) + "\nI'll wait for the output.", note="call followed by prose")

# =========================================================================
# UNREPAIRABLE (must stay untouched)
# =========================================================================
add("U01", "unp", "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/app\n</tool_call>")
add("U02", "unp", "<tool_call>\n{\"name\": \"delete_everything\", \"arguments\": {}}\n</tool_call>")
add("U03", "unp", "<tool_call>\n{\"name\": \"run_command\", \"arguments\": {\"command\": \"sleep\", \"timeout\": 1", finish="stop")
add("U04", "unp", "<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n<parameter=content>\nprint(1)", finish="length")
add("U05", "unp", "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.py\"}}}\n</tool_call>", note="extra brace (common Qwen2.5 slip)")
