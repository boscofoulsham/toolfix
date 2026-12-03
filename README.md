# toolfix

A small OpenAI-compatible proxy that sits between your coding agent and a local model server (Ollama, vLLM, LM Studio, llama.cpp) and repairs broken tool calls, so the agent stops stalling.

## Why

I kept pointing tool-using agents at local open-weight models and watching them stall: the model had clearly decided to call a tool, but the call came back as text in `content` (Hermes JSON, Qwen3-Coder XML, `[TOOL_CALLS]`, bare JSON), wrapped in `<think>`, slightly malformed, or not at all. Server-side parsers fix this per model and per release, and they lag behind new models. toolfix fixes it once, in front of any OpenAI-compatible server, and leaves everything else alone.

Some of the reports that made me build it:

- [ollama/ollama#14493](https://github.com/ollama/ollama/issues/14493): Qwen 3.5 27B tool calling "completely non-functional"; calls arrive as `<tool_call><function=...>` text.
- [vllm-project/vllm#39056](https://github.com/vllm-project/vllm/issues/39056): vLLM loses Qwen3.5 tool calls when the XML is emitted inside `<think>`.
- [QwenLM/Qwen3-Coder#475](https://github.com/QwenLM/Qwen3-Coder/issues/475): Qwen3-Coder 30B drops the opening `<tool_call>` tag, so the server never sees a call.

## Real output

`toolfix parse` repairs a saved response offline. This is the Qwen3-Coder XML example shipped in `examples/`, run with the installed CLI (verbatim):

```text
$ toolfix parse examples/qwen3-coder-response.json --tools examples/tools.json
status:  repaired (2 tool calls)
format:  qwen3_coder_xml

before (message.content, finish_reason=stop):
  <think>
  The test for the invoice total is failing. I should read the test before touching the code.
  </think>
  I'll read the failing test first, then run it on its own.

  <tool_call>
  <function=read_file>
  <parameter=path>
  tests/test_invoice.py
  </parameter>
  <parameter=max_lines>
  80
  </parameter>
  </function>
  </tool_call>
  <tool_call>
  <function=run_command>
  <parameter=command>
  pytest tests/test_invoice.py -q
  </parameter>
  <parameter=timeout_seconds>
  120
  </parameter>
  </function>
  </tool_call>

after (finish_reason=tool_calls):
  content: "I'll read the failing test first, then run it on its own."
  tool_calls[0]: read_file {"path": "tests/test_invoice.py", "max_lines": 80}
  tool_calls[1]: run_command {"command": "pytest tests/test_invoice.py -q", "timeout_seconds": 120}
```

Note `max_lines` and `timeout_seconds` became integers because the tool schema says so, the reasoning was stripped, and the prose was kept.

`examples/demo.py` runs the real proxy (`toolfix serve`) between a plain HTTP client and a fake model server that answers in Qwen3-Coder XML. Output of one run (verbatim; the call id is random):

```text
$ python examples/demo.py
x-toolfix: repaired  x-toolfix-format: qwen3_coder_xml
{
  "index": 0,
  "message": {
    "role": "assistant",
    "content": "I'll read the failing test first.",
    "tool_calls": [
      {
        "id": "call_YqvQbWUYUQ6kxaJZFdtU6kwc",
        "type": "function",
        "function": {
          "name": "read_file",
          "arguments": "{\"path\": \"tests/test_invoice.py\", \"max_lines\": 80}"
        }
      }
    ]
  },
  "finish_reason": "tool_calls"
}

proxy log (stderr):
toolfix 0.1.0 listening on http://127.0.0.1:47203/v1 -> http://127.0.0.1:47250 (retries=1, strip-think=on)
toolfix: 200 POST /v1/chat/completions model=qwen3-coder-xml stream=no repaired format=qwen3_coder_xml calls=1 retries=0 90ms
```

## Quickstart

You need [uv](https://docs.astral.sh/uv/) (or pip) and Python 3.10 or newer.

```sh
# 1. start the proxy in front of your model server (Ollama here)
uvx toolfix serve --upstream http://localhost:11434

# 2. point your agent's OpenAI-compatible base URL at the proxy
#    http://127.0.0.1:4000/v1   (any API key; it is passed through untouched)
```

Check whether your model needs it at all (sends one canned tool-calling request straight to the model server and shows raw vs repaired):

```sh
uvx toolfix test --upstream http://localhost:11434 --model qwen3-coder:30b
```

> **Try it before it's published.** toolfix is not on PyPI yet, so `uvx toolfix` will not find it. From a checkout of this repository:
>
> ```sh
> uv build
> uvx --from ./dist/toolfix-0.1.0-py3-none-any.whl toolfix parse examples/qwen3-coder-response.json --tools examples/tools.json
> uvx --from ./dist/toolfix-0.1.0-py3-none-any.whl toolfix serve --upstream http://localhost:11434
> ```
>
> or `pip install ./dist/toolfix-0.1.0-py3-none-any.whl` into any virtualenv and run `toolfix ...`.

## Usage

### `toolfix serve`

```text
toolfix serve --upstream URL [--host 127.0.0.1] [--port 4000] [--retries 1]
              [--no-strip-think] [--strict-schema] [--log-content]
              [--timeout 600] [--quiet]
```

| Flag | Default | What it does |
| --- | --- | --- |
| `--upstream URL` | required | Model server base URL. `http://host:port` and `http://host:port/v1` both work. |
| `--host` | `127.0.0.1` | Address to listen on. Anything other than localhost exposes your model server; toolfix has no auth of its own. |
| `--port` | `4000` | Port to listen on (`0` picks a free one and prints it). |
| `--retries N` | `1` | Resend the identical request up to N times when the reply is empty (no content and no tool call). |
| `--no-strip-think` | off | Keep `<think>...</think>` reasoning in `content`. By default it is removed when the request has tools. |
| `--strict-schema` | off | If a recovered call's arguments fail the tool's JSON schema (missing required key, wrong type), leave the response untouched instead. |
| `--log-content` | off | Also log model output before and after repair, plus repair notes. Off by default: toolfix never logs content otherwise. |
| `--timeout SECONDS` | `600` | Upstream read timeout. Timeouts become HTTP 504, unreachable upstreams 502. |
| `--quiet` | off | No per-request log lines. |

Every request goes to the upstream unchanged, headers (including `Authorization`) included. Only `POST .../chat/completions` requests that define `tools` (or legacy `functions`) and do not set `tool_choice: "none"` are inspected. Everything else, including chat requests without tools, streams through byte for byte.

One line per request goes to stderr:

```text
toolfix: 200 POST /v1/chat/completions model=qwen3-coder-xml stream=no repaired format=qwen3_coder_xml calls=1 retries=0 90ms
```

Inspected responses carry headers: `x-toolfix` (`repaired`, `normalised`, `unparsed`, `think-stripped`, `unchanged`, or `skipped` when the upstream body is not a completion), `x-toolfix-format` and `x-toolfix-retries`. `GET /toolfix/stats` returns counters as JSON (requests, repaired, normalised, unparsed, retries, upstream errors, repairs per format, uptime).

### `toolfix parse`

```text
toolfix parse FILE --tools TOOLS.json [--json] [--no-strip-think] [--strict-schema]
              [--finish-reason stop] [-o OUT.json [--force]]
```

Repairs a saved response offline and prints before/after. `FILE` can be a full `chat.completion` JSON, a single message object, or a text file with the raw model output. `TOOLS.json` is a list of tools or a whole request body with `tools`/`functions`. `--json` prints the machine-readable result. `-o` also writes the repaired response; it refuses to overwrite an existing file unless you add `--force`. Nothing is sent anywhere.

### `toolfix test`

```text
toolfix test --upstream URL --model NAME [--api-key KEY] [--timeout 300] [--json]
```

Sends one canned request (a `read_file` / `list_dir` tool pair and "open src/app.py") straight to the model server, then prints the raw reply, what toolfix would turn it into, and a verdict: `native`, `normalised`, `repaired`, `unparsed` or `no tool call`. The key can also come from `TOOLFIX_API_KEY`.

### Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Success. `parse`: repaired or nothing to repair. `test`: the model produced a usable tool call. `serve`: stopped with Ctrl-C. |
| 1 | Unexpected internal error (please report it). |
| 2 | Usage or input error: bad flags, unreadable file, port in use, bad `--upstream`, `-o` target exists. |
| 3 | `parse`/`test`: a tool call was found but could not be repaired safely; `test`: no tool call at all. |
| 4 | `test`: the model server could not be reached or returned an error. |

There is no colour output, so nothing changes when stdout is not a terminal; `NO_COLOR` is respected trivially.

## Configuration

Model server URLs (their usual defaults):

| Server | `--upstream` |
| --- | --- |
| Ollama | `http://localhost:11434` |
| vLLM | `http://localhost:8000` |
| LM Studio | `http://localhost:1234` |
| llama.cpp `llama-server` | `http://localhost:8080` |

Agents: use the agent's **OpenAI-compatible** provider and set its base URL to `http://127.0.0.1:4000/v1`. Providers that speak Ollama's native `/api/chat` API bypass toolfix's repair (they pass straight through).

- **Cline**: Settings, API Provider "OpenAI Compatible", Base URL `http://127.0.0.1:4000/v1`, any API key, Model ID as your server names it ([Cline docs](https://docs.cline.bot/provider-config/openai-compatible)).
- **opencode**: in `opencode.json`, a provider using `"npm": "@ai-sdk/openai-compatible"` with `"options": {"baseURL": "http://127.0.0.1:4000/v1"}` ([opencode docs](https://opencode.ai/docs/en/providers/)).
- **Anything built on an OpenAI SDK**: set the base URL (for example `OpenAI(base_url="http://127.0.0.1:4000/v1")`).

There is no config file and no environment variable for `serve`; everything is a flag.

### Formats it repairs

A call is only accepted when its name matches a tool in the request (exactly, or ignoring case and `-`/`_`), and its arguments parse to a JSON object. Each format's source is cited next to its parser in `src/toolfix/formats.py`.

| `x-toolfix-format` | Looks like | Models | Source |
| --- | --- | --- | --- |
| `hermes` | `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` | Qwen2.5, Qwen3, QwQ, Hermes | vLLM `hermes` parser and template; [Qwen function calling docs](https://qwen.readthedocs.io/en/latest/framework/function_call.html) |
| `qwen3_coder_xml` | `<tool_call><function=NAME><parameter=KEY>value</parameter></function></tool_call>`, also without the opening tag | Qwen3-Coder, Qwen3.5 | vLLM `qwen3_xml`/`qwen3_coder` parser ([tool calling docs](https://docs.vllm.ai/en/stable/features/tool_calling.html)) |
| `mistral` | `[TOOL_CALLS][{...}]`, `[TOOL_CALLS]NAME[CALL_ID]id[ARGS]{...}`, `[TOOL_CALLS]NAME[ARGS]{...}` | Mistral 7B v0.3, Mistral Small 3.2, Ministral 3, Magistral | `mistral-common` instruct tokenisers (before v11, v11, v13 and later) |
| `bare_json` | whole reply is `{"name": ..., "parameters": {...}}` (or a list, or `;`-separated) | Llama 3.1, 3.2, 4 and others | [Llama 3.1 prompt format](https://dev.meta.ai/llama/docs/model-cards-and-prompt-formats/llama3_1) |
| `llama_json` | `<|python_tag|>{"name": ..., "parameters": {...}}` | Llama 3.x | same |
| `pythonic` | whole reply is `[read_file(path='a.py')]` (parsed with `ast`, never evaluated) | Llama 3.2 1B/3B, Llama 4, ToolACE | [vLLM tool calling docs](https://docs.vllm.ai/en/stable/features/tool_calling.html) |
| `deepseek` | `<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>...<｜tool▁sep｜>...` (V3/R1 and V3.1 layouts) | DeepSeek-V3-0324, R1-0528, V3.1 | vLLM `deepseek_v3`/`deepseek_v31` parsers and V3.1 template |
| `harmony` | `<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>{...}<|call|>` | gpt-oss | [OpenAI harmony guide](https://developers.openai.com/cookbook/articles/openai-harmony) |
| `gemma` | `<|tool_call>call:NAME{key:<|"|>value<|"|>}<tool_call|>`, FunctionGemma's `<start_function_call>` form | Gemma 4, FunctionGemma | [Gemma 4 prompt formatting](https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4) |
| `fenced_json` | a ```` ```json ```` or ```` ```tool_call ```` block holding `{"name": ..., "arguments": ...}` | models prompted with tools but no native format | no official source: a heuristic |

A suffix `@reasoning` (for example `hermes@reasoning`) means the call was found inside `<think>` or the `reasoning_content`/`reasoning` field, with nothing else in the reply ([vllm-project/vllm#39056](https://github.com/vllm-project/vllm/issues/39056)). Only the tagged formats are trusted there.

It also normalises tool calls the server did parse: `arguments` sent as an object instead of a string, invalid JSON in `arguments`, double-encoded arguments, missing `id`/`type`, a tool name in the wrong case, and `finish_reason: "stop"` next to tool calls.

Argument repairs: trailing commas, single quotes, `True`/`False`/`None`, unquoted keys, raw newlines in strings, unknown escapes, and a missing final `}`/`]` (only when the text stops right after a complete value, and never when `finish_reason` is `length`). Then obvious type slips are fixed from the tool schema (`"3"` to `3` for an integer, `"true"` to `true`, a JSON string to an object or array). If anything would need a guess, the response is left exactly as the server sent it and marked `x-toolfix: unparsed`.

## How it works

1. The proxy (a small ASGI app on uvicorn, upstream calls through httpx) forwards every request.
2. For chat completions with tools, it reads the whole upstream reply (if the client asked for a stream, it asks the upstream for a non-streaming reply instead).
3. A pure-function parser looks for tool calls in `content`, outside reasoning and code blocks, and cuts them out, keeping any prose.
4. It builds `message.tool_calls` (ids `call_<24 random chars>`, `type: "function"`, arguments as a JSON string) and sets `finish_reason: "tool_calls"`.
5. If the reply was empty, it retries. Then it returns JSON, or replays the result as a valid SSE stream (role delta, content, tool call deltas with index/id/name/arguments, finish chunk, usage chunk when `stream_options.include_usage` is set, `data: [DONE]`).

Dependencies: `httpx` (async upstream client with streaming and timeouts) and `uvicorn` (the HTTP server). No framework, no telemetry, no network calls other than to your `--upstream`.

## Limits

- **Not tested against live models by me.** Every format was implemented from the documentation and parser sources cited above and tested with fixtures and a fake model server. If your model emits something toolfix misses or gets wrong, please open an issue with the raw response (`toolfix serve --log-content`, or `toolfix test --json`).
- **Streaming with tools is buffered.** When tools are present and the client asks for a stream, nothing is sent until the model has finished; the stream is then replayed in one go. Long generations feel slower, and an agent with a short time-to-first-token timeout may give up. Requests without tools stream normally.
- **False positives are possible.** A well-formed call to one of your tools written in plain prose (not in a code span) is converted, as is a whole reply that is a JSON object shaped exactly like a call to one of your tools. ```` ```json ```` blocks only count when every code block in the reply is a call and nothing follows the last one.
- **Format edge cases.** In Qwen3-Coder XML, a parameter value that itself contains `</parameter>` or `</function>` cannot be parsed reliably. Gemma 4 booleans, arrays and nested objects are not documented by Google; they are parsed with the same lenient JSON reader, unconfirmed. Harmony is only recognised with its special tokens. The DeepSeek layouts come from vLLM's parsers and template, not DeepSeek's own documentation. DeepSeek V3.2/V4, Kimi K2, GLM and Granite formats are not supported.
- **Server-side failures can't be repaired.** If the model server's own parser fails and returns an error (for example [ollama/ollama#15315](https://github.com/ollama/ollama/issues/15315)), the raw text never reaches toolfix; the error is passed through.
- **Only `/chat/completions` is inspected.** The Responses API, `/v1/completions` and Ollama's native `/api/chat` pass through untouched. Aider mostly edits through text formats rather than tool calls, so it gains little.
- Calls recovered from the Mistral format get 9-character alphanumeric ids instead of `call_...`, because Mistral chat templates reject other ids.
- With the legacy `functions` API only one call can be returned; a reply with several calls is left unchanged.
- Retries resend the identical request; at temperature 0 the same empty reply may come back.
- Removing `<think>` from `content` hides reasoning from agents that show it; use `--no-strip-think`. The separate `reasoning_content`/`reasoning` field is left as is, apart from a tool call cut out of it.
- Counters in `/toolfix/stats` live in memory and reset on restart.
- Developed and tested on Linux with Python 3.10 to 3.13. It is pure Python and should work on macOS and Windows, but I have not run it there.

## Contributing

```sh
uv sync                     # Python 3.10+; installs the dev tools (pytest, ruff, openai)
uv run pytest --cov=toolfix # unit tests, fuzzing, and end-to-end tests through the real proxy
uv run ruff check . && uv run ruff format --check .
```

`tests/fake_upstream.py` is a stdlib-only fake model server with one scenario per format (`python tests/fake_upstream.py --port 47250` runs it by hand). To add a format: add a parser with its source cited in `src/toolfix/formats.py`, a scenario to the fake upstream, and true-positive, malformed and false-positive tests. The end-to-end tests use ports 47200 to 47299 on 127.0.0.1.

## License

MIT. See [LICENSE](LICENSE).
