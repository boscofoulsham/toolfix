"""Command line interface: ``toolfix serve``, ``toolfix parse``, ``toolfix test``."""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import socket
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from . import __version__
from .jsontext import dumps, load_json
from .repair import Options, Outcome, repair_response

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_UNPARSED = 3
EXIT_UPSTREAM = 4

EPILOG = """exit codes:
  0  success (parse: repaired or nothing to repair; test: the model produced a usable tool call)
  1  unexpected internal error
  2  usage or input error (bad flags, unreadable file, port in use, bad upstream URL)
  3  parse/test: a tool call was found but could not be repaired safely, or no tool call at all (test)
  4  test: the upstream could not be reached or returned an error
"""


class UsageError(Exception):
    pass


def _add_version(p: argparse.ArgumentParser) -> None:
    p.add_argument("--version", action="version", version=f"toolfix {__version__}")


def _add_reasoning(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--reasoning",
        choices=["leading", "lone-close"],
        default="leading",
        help="what counts as reasoning: 'leading' = a complete <think>...</think> at the start (default); "
        "'lone-close' also treats leading text ending in a lone </think> as reasoning (DeepSeek-R1 "
        "templates that put <think> in the prompt)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="toolfix",
        description=(
            "OpenAI-compatible proxy that repairs broken tool calls from local models "
            "(Ollama, vLLM, LM Studio, llama.cpp) before they reach your coding agent."
        ),
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_version(parser)
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    serve = sub.add_parser(
        "serve",
        help="run the proxy",
        description="Run the proxy. Point your agent's OpenAI base URL at http://HOST:PORT/v1.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_version(serve)
    serve.add_argument("--upstream", required=True, help="model server base URL, e.g. http://localhost:11434 (Ollama)")
    serve.add_argument("--host", default="127.0.0.1", help="address to listen on (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=4000, help="port to listen on (default: 4000)")
    serve.add_argument(
        "--retries", type=int, default=1, help="retries when the model returns an empty reply (default: 1)"
    )
    serve.add_argument("--no-strip-think", action="store_true", help="keep <think>...</think> reasoning in content")
    _add_reasoning(serve)
    serve.add_argument(
        "--strict-schema",
        action="store_true",
        help="leave a recovered call untouched if its arguments fail the tool's JSON schema",
    )
    serve.add_argument(
        "--log-content", action="store_true", help="log model output before/after repair (off by default)"
    )
    serve.add_argument("--timeout", type=float, default=600.0, help="upstream read timeout in seconds (default: 600)")
    serve.add_argument(
        "--keepalive",
        type=float,
        default=10.0,
        help="seconds between SSE keep-alive comments while a streaming tool request is buffered; "
        "0 turns them off (default: 10)",
    )
    serve.add_argument("--quiet", action="store_true", help="no per-request log lines")

    parse = sub.add_parser(
        "parse",
        help="repair a saved response offline",
        description=(
            "Repair a saved chat completion response (JSON) or raw model text, using the "
            "tools from a JSON file. Prints before/after; nothing is sent anywhere."
        ),
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_version(parse)
    parse.add_argument("file", help="response JSON (chat.completion or a message), or a text file of raw content")
    parse.add_argument(
        "--tools", required=True, help="JSON file: a list of tools, or a request body with 'tools'/'functions'"
    )
    parse.add_argument("--json", action="store_true", help="print the repaired response as JSON")
    parse.add_argument("--no-strip-think", action="store_true", help="keep <think>...</think> reasoning")
    _add_reasoning(parse)
    parse.add_argument("--strict-schema", action="store_true", help="refuse calls whose arguments fail the schema")
    parse.add_argument("-o", "--output", help="also write the repaired response JSON to this file")
    parse.add_argument("--force", action="store_true", help="allow --output to overwrite an existing file")
    parse.add_argument(
        "--finish-reason", help="override finish_reason when FILE is raw text (default: stop)", default="stop"
    )

    test = sub.add_parser(
        "test",
        help="check whether your model needs toolfix",
        description=(
            "Send one canned tool-calling request straight to your model server and show the raw "
            "reply next to what toolfix would turn it into."
        ),
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_version(test)
    test.add_argument("--upstream", required=True, help="model server base URL, e.g. http://localhost:11434")
    test.add_argument("--model", required=True, help="model name as the server knows it, e.g. qwen3-coder:30b")
    test.add_argument(
        "--api-key", default=os.environ.get("TOOLFIX_API_KEY"), help="bearer token if the server needs one"
    )
    test.add_argument("--timeout", type=float, default=300.0, help="seconds to wait (default: 300)")
    test.add_argument("--json", action="store_true", help="machine-readable output")
    return parser


# -- helpers -------------------------------------------------------------------


def _check_upstream(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise UsageError(
            f"--upstream must be an http:// or https:// URL, got {url!r} (for example http://localhost:11434)"
        )
    return url.rstrip("/")


def _read_text(path: str, what: str) -> str:
    """Read a file as UTF-8 in binary mode, so CRLF and CR reach the parser unchanged."""
    try:
        return Path(path).read_bytes().decode("utf-8")
    except FileNotFoundError:
        raise UsageError(f"{what} file not found: {path}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise UsageError(f"cannot read {what} file {path}: {exc}") from None


def _read_json_file(path: str, what: str) -> Any:
    text = _read_text(path, what)
    try:
        return load_json(text)
    except ValueError as exc:
        raise UsageError(f"{what} file {path} is not valid JSON: {exc}") from None


def _load_tools(path: str) -> dict[str, Any]:
    data = _read_json_file(path, "tools")
    if isinstance(data, list):
        request = {"tools": data}
    elif isinstance(data, dict) and ("tools" in data or "functions" in data):
        request = data
    else:
        raise UsageError(f"{path}: expected a JSON list of tools or an object with a 'tools' key")
    from .schema import tools_from_request

    if not tools_from_request(request)[0]:
        raise UsageError(f"{path}: no usable tool definitions found")
    return request


def _load_response(path: str, finish_reason: str) -> dict[str, Any]:
    """Load a chat.completion, a message object, or raw model output.

    Anything that is not a completion or a message is treated as the raw
    text the model produced, including text that happens to be JSON (a Llama
    bare-JSON reply, for example).
    """
    text = _read_text(path, "response")
    try:
        data = load_json(text)
    except ValueError:
        data = None
    if isinstance(data, dict) and isinstance(data.get("choices"), list):
        return data
    if isinstance(data, dict) and "content" in data and "role" in data:
        message = data
    else:
        message = {"role": "assistant", "content": text}
    return {
        "object": "chat.completion",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
    }


def _indent(text: str, prefix: str = "  ") -> str:
    if not text:
        return prefix + "(empty)"
    return "\n".join(prefix + line if line.strip() else "" for line in text.splitlines())


def _describe(original: dict[str, Any], outcome: Outcome) -> str:
    lines: list[str] = []
    status = outcome.status
    lines.append(
        f"status:  {status}"
        + (f" ({outcome.calls} tool call{'s' if outcome.calls != 1 else ''})" if outcome.calls else "")
    )
    if outcome.formats:
        lines.append(f"format:  {', '.join(outcome.formats)}")
    for i, choice in enumerate(original.get("choices") or []):
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message") or {}
        label = f"choices[{i}]" if len(original["choices"]) > 1 else "message"
        lines.append("")
        lines.append(f"before ({label}.content, finish_reason={choice.get('finish_reason')}):")
        content = msg.get("content")
        lines.append(_indent(content if isinstance(content, str) else dumps(content)))
        if msg.get("tool_calls"):
            lines.append("before (tool_calls):")
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                lines.append(f"  {fn.get('name')} {fn.get('arguments')!r}")
        new_choice = (outcome.response.get("choices") or [])[i] if outcome.changed else choice
        new_msg = new_choice.get("message") or {}
        lines.append("")
        lines.append(f"after (finish_reason={new_choice.get('finish_reason')}):")
        if not outcome.changed:
            lines.append("  unchanged")
            continue
        new_content = new_msg.get("content")
        lines.append(f"  content: {dumps(new_content)}")
        for k, tc in enumerate(new_msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            lines.append(f"  tool_calls[{k}]: {fn.get('name')} {fn.get('arguments')}")
        if new_msg.get("function_call"):
            fc = new_msg["function_call"]
            lines.append(f"  function_call: {fc.get('name')} {fc.get('arguments')}")
    if outcome.notes:
        lines.append("")
        lines.append("notes:")
        lines.extend(f"  - {n}" for n in outcome.notes)
    return "\n".join(lines)


# -- commands ------------------------------------------------------------------


def cmd_parse(args: argparse.Namespace) -> int:
    request = _load_tools(args.tools)
    response = _load_response(args.file, args.finish_reason)
    out_path = Path(args.output) if args.output else None
    if out_path and out_path.exists() and not args.force:
        raise UsageError(f"{out_path} already exists; pass --force to overwrite it")
    outcome = repair_response(
        request,
        response,
        Options(strip_think=not args.no_strip_think, strict_schema=args.strict_schema, reasoning=args.reasoning),
    )
    if args.json:
        print(
            dumps(
                {
                    "status": outcome.status,
                    "formats": outcome.formats,
                    "notes": outcome.notes,
                    "response": outcome.response,
                },
                indent=2,
            )
        )
    else:
        print(_describe(response, outcome))
    if out_path:
        out_path.write_text(dumps(outcome.response, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out_path}", file=sys.stderr)
    return EXIT_UNPARSED if outcome.status == "unparsed" else EXIT_OK


TEST_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the project and return its contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to the project root"},
                    "max_lines": {"type": "integer", "description": "Stop after this many lines"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List the files in a directory.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]

TEST_MESSAGES = [
    {"role": "system", "content": "You are a coding assistant. Use the tools to look at files before answering."},
    {"role": "user", "content": "Open src/app.py (first 50 lines only) and tell me what it does."},
]


def cmd_test(args: argparse.Namespace) -> int:
    import httpx

    from .proxy import upstream_url

    base = _check_upstream(args.upstream)
    request = {
        "model": args.model,
        "messages": TEST_MESSAGES,
        "tools": TEST_TOOLS,
        "temperature": 0,
        "max_tokens": 1024,
        "stream": False,
    }
    headers = {"content-type": "application/json"}
    if args.api_key:
        headers["authorization"] = f"Bearer {args.api_key}"
    url = upstream_url(base, "/v1/chat/completions")
    try:
        with httpx.Client(timeout=args.timeout, trust_env=False) as client:
            resp = client.post(url, json=request, headers=headers)
    except httpx.HTTPError as exc:
        print(f"toolfix test: could not reach {url}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_UPSTREAM
    if resp.status_code >= 400:
        print(f"toolfix test: {url} returned HTTP {resp.status_code}: {resp.text[:500]}", file=sys.stderr)
        return EXIT_UPSTREAM
    try:
        data = load_json(resp.content)
    except ValueError:
        print(f"toolfix test: {url} did not return JSON: {resp.text[:200]!r}", file=sys.stderr)
        return EXIT_UPSTREAM
    if not isinstance(data, dict):
        print(f"toolfix test: {url} did not return a JSON object: {resp.text[:200]!r}", file=sys.stderr)
        return EXIT_UPSTREAM
    outcome = repair_response(request, data, Options())
    final_calls = []
    for c in (outcome.response or {}).get("choices") or []:
        final_calls.extend(((c or {}).get("message") or {}).get("tool_calls") or [])
    native = any(((c or {}).get("message") or {}).get("tool_calls") for c in data.get("choices") or [])
    if native and outcome.status in ("unchanged", "think-stripped"):
        verdict, code = (
            "native: the model returned a proper tool call; toolfix had nothing to fix for this prompt",
            EXIT_OK,
        )
    elif native and outcome.status == "normalised":
        verdict, code = "normalised: the tool call was native but needed cleaning (see notes)", EXIT_OK
    elif outcome.status == "repaired":
        verdict, code = (
            "repaired: the model wrote the tool call as text; toolfix turned it into a real tool call",
            EXIT_OK,
        )
    elif outcome.status == "unparsed":
        verdict, code = (
            "unparsed: something that looks like a tool call came back but could not be repaired safely",
            EXIT_UNPARSED,
        )
    else:
        verdict, code = "no tool call: the model answered without calling a tool", EXIT_UNPARSED
    if args.json:
        print(
            dumps(
                {
                    "verdict": verdict.split(":")[0],
                    "status": outcome.status,
                    "formats": outcome.formats,
                    "notes": outcome.notes,
                    "raw": data,
                    "repaired": outcome.response,
                },
                indent=2,
            )
        )
    else:
        print(f"upstream: {url}")
        print(f"model:    {args.model}")
        print(_describe(data, outcome))
        print("")
        print(f"verdict: {verdict}")
    return code


def cmd_serve(args: argparse.Namespace) -> int:
    upstream = _check_upstream(args.upstream)
    if not (0 <= args.port <= 65535):
        raise UsageError(f"--port must be between 0 and 65535, got {args.port}")
    if args.retries < 0:
        raise UsageError("--retries must be 0 or more")
    if args.timeout <= 0:
        raise UsageError("--timeout must be positive")
    if args.keepalive < 0:
        raise UsageError("--keepalive must be 0 or more")
    import uvicorn

    from .proxy import ProxyConfig, ToolfixApp
    from .worker import limit_heap_growth

    family = socket.AF_INET6 if ":" in args.host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((args.host, args.port))
    except OSError as exc:
        sock.close()
        raise UsageError(f"cannot listen on {args.host}:{args.port}: {exc.strerror or exc}") from None
    # Listen now so connections made right after the banner queue up instead
    # of being refused while uvicorn starts.
    sock.listen(2048)
    port = sock.getsockname()[1]
    config = ProxyConfig(
        upstream=upstream,
        retries=args.retries,
        strip_think=not args.no_strip_think,
        reasoning=args.reasoning,
        strict_schema=args.strict_schema,
        log_content=args.log_content,
        quiet=args.quiet,
        timeout=args.timeout,
        keepalive=args.keepalive,
        # start the worker processes for large bodies with the server, so the
        # first large reply does not wait for them to import
        warm_workers=True,
    )
    app = ToolfixApp(config)
    limit_heap_growth()  # large bodies come and go; give their memory back
    shown_host = f"[{args.host}]" if family == socket.AF_INET6 else args.host
    print(
        f"toolfix {__version__} listening on http://{shown_host}:{port}/v1 -> {upstream} "
        f"(retries={args.retries}, strip-think={'off' if args.no_strip_think else 'on'})",
        file=sys.stderr,
        flush=True,
    )
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"toolfix: note: listening on {args.host} exposes your model server to the network", file=sys.stderr)
    # An upstream that breaks off mid-body is reported by toolfix's own log line
    # ("upstream stream broke"); uvicorn's generic message would only repeat it.
    logging.getLogger("uvicorn.error").addFilter(
        lambda record: "returned without completing response" not in record.getMessage()
    )
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            log_level="warning",
            access_log=False,
            server_header=False,
            date_header=False,
            lifespan="on",
        )
    )
    with contextlib.suppress(KeyboardInterrupt):
        server.run(sockets=[sock])
    print("toolfix: stopped", file=sys.stderr, flush=True)
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return EXIT_USAGE
    handlers = {"serve": cmd_serve, "parse": cmd_parse, "test": cmd_test}
    try:
        return handlers[args.command](args)
    except UsageError as exc:
        print(f"toolfix: error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # pragma: no cover - last-resort guard
        print(f"toolfix: internal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("toolfix: please report this at https://github.com/boscofoulsham/toolfix/issues", file=sys.stderr)
        return EXIT_ERROR
