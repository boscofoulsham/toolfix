# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-03

### Added

- `toolfix serve`: OpenAI-compatible proxy that repairs tool calls written into `message.content` for requests that define tools, and passes everything else through untouched.
- Parsers for Hermes (`<tool_call>` JSON), Qwen3-Coder XML (including a missing opening tag), Mistral `[TOOL_CALLS]` (tokeniser layouts before v11, v11, and v13 and later), Llama JSON and `<|python_tag|>`, pythonic lists, DeepSeek V3/R1/V3.1 special tokens, gpt-oss harmony, Gemma 4 / FunctionGemma, and fenced JSON.
- Recovery of tool calls emitted inside `<think>` or the `reasoning_content`/`reasoning` field when nothing else was returned.
- Normalisation of native tool calls: object or invalid-JSON `arguments`, missing ids, wrong-case names, `finish_reason`.
- Conservative JSON repair and JSON-schema type coercion for arguments; anything ambiguous is left unchanged and marked `x-toolfix: unparsed`.
- Think stripping, empty-reply retries, SSE re-emission for streaming clients (with `stream_options.include_usage`), `x-toolfix*` headers, one log line per request and `GET /toolfix/stats`.
- Llama 3.1 `<function=NAME>{json}</function>` custom-tool calls, and Gemma 4 calls ending in `<turn|>`.
- Conservative detection: markup inside code, quoted mid-sentence or followed by prose is never converted; fenced JSON only when it is the whole reply; tool definitions and JSON Schema arguments are never calls; whole-reply JSON is not converted when the request sets a JSON `response_format`. Labelled corpora guard this.
- Only a leading reasoning block is stripped; `<think>` text in code, prose or tool arguments is kept.
- Qwen3-Coder XML parsed by structure, so values may contain `<tool_call>`, `<function=...>` or `</parameter>` text.
- Client disconnects cancel the upstream request; no shared cookie jar and no added default headers; bodies on any method are forwarded; unchanged non-streaming replies are passed back byte for byte; SSE keep-alive comments (`--keepalive`) while a streaming tool request is buffered; `usage` summed over retries; a number at the end of truncated JSON is never completed.
- Tool calls are parsed on the raw reply before reasoning is decided; only a complete leading `<think>...</think>` is reasoning by default, and a lone `</think>` only with `--reasoning lone-close` (DeepSeek-R1 templates).
- Indented (4-space or tab) Markdown code blocks count as code; CRLF/CR handled by every parser's trimming rules; Gemma 4 `<|tool_response>` after a call; leaked end-of-turn tokens removed from the remaining content.
- Corpora: the round-2 reviewer's 105 replies and 30 more, 212 labelled replies in total.
- `toolfix parse` for offline repair of saved responses (`-o` refuses to overwrite without `--force`) and `toolfix test` to check a model server directly.
