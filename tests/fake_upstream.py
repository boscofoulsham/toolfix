"""A fake OpenAI-compatible model server for tests and the demo.

It answers ``POST /v1/chat/completions`` with a canned reply chosen by the
request's ``model`` field, so each scenario reproduces one way a local model
server hands back a broken tool call. Standard library only.

Run it directly for a manual demo::

    python tests/fake_upstream.py --port 47250
"""

from __future__ import annotations

import argparse
import gzip
import json
import select
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

XML_CALL = (
    "I'll read the failing test first.\n\n"
    "<tool_call>\n<function=read_file>\n<parameter=path>\ntests/test_invoice.py\n</parameter>\n"
    "<parameter=max_lines>\n80\n</parameter>\n</function>\n</tool_call>"
)
HERMES_CALL = '<tool_call>\n{"name": "read_file", "arguments": {"path": "src/app.py"}}\n</tool_call>'

#: model name -> message fields (and optionally finish_reason)
SCENARIOS: dict[str, dict[str, Any]] = {
    "native": {
        "message": {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_native1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "src/app.py"}'},
                }
            ],
        },
        "finish_reason": "tool_calls",
    },
    "native-object-args": {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_obj", "type": "function", "function": {"name": "read_file", "arguments": {"path": "a.py"}}}
            ],
        },
        "finish_reason": "tool_calls",
    },
    "native-bad-json": {
        "message": {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_bad",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{'path': 'a.py', 'max_lines': '20',}"},
                }
            ],
        },
        "finish_reason": "tool_calls",
    },
    "hermes": {"message": {"role": "assistant", "content": HERMES_CALL}},
    "qwen3-coder-xml": {"message": {"role": "assistant", "content": XML_CALL}},
    "mistral": {
        "message": {
            "role": "assistant",
            "content": '[TOOL_CALLS][{"name": "read_file", "arguments": {"path": "src/app.py"}}]',
        }
    },
    "mistral-v11": {"message": {"role": "assistant", "content": '[TOOL_CALLS]read_file[ARGS]{"path": "src/app.py"}'}},
    "llama-json": {
        "message": {"role": "assistant", "content": '{"name": "read_file", "parameters": {"path": "src/app.py"}}'}
    },
    "llama-python-tag": {
        "message": {
            "role": "assistant",
            "content": '<|python_tag|>{"name": "read_file", "parameters": {"path": "src/app.py"}}<|eom_id|>',
        }
    },
    "fenced": {
        "message": {
            "role": "assistant",
            "content": '```json\n{"name": "read_file", "arguments": {"path": "src/app.py"}}\n```',
        }
    },
    "deepseek-v31": {
        "message": {
            "role": "assistant",
            "content": (
                "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>read_file<｜tool▁sep｜>"
                '{"path": "src/app.py"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
            ),
        }
    },
    "harmony": {
        "message": {
            "role": "assistant",
            "content": (
                "<|channel|>analysis<|message|>Need to read the file.<|end|><|start|>assistant"
                '<|channel|>commentary to=functions.read_file <|constrain|>json<|message|>{"path":"src/app.py"}<|call|>'
            ),
        }
    },
    "gemma4": {
        "message": {
            "role": "assistant",
            "content": '<|tool_call>call:read_file{path:<|"|>src/app.py<|"|>,max_lines:50}<tool_call|>',
        }
    },
    "pythonic": {"message": {"role": "assistant", "content": "[read_file(path='src/app.py', max_lines=50)]"}},
    "plain": {"message": {"role": "assistant", "content": "The file defines a small web app."}},
    "think-only-call": {
        "message": {
            "role": "assistant",
            "content": "<think>\nI need the file.\n" + HERMES_CALL + "\n</think>\n",
        }
    },
    "reasoning-field-call": {
        "message": {
            "role": "assistant",
            "content": "",
            "reasoning_content": "I should open it.\n" + XML_CALL.split("\n\n", 1)[1],
        }
    },
    "always-empty": {"message": {"role": "assistant", "content": ""}},
    "think-plain": {"message": {"role": "assistant", "content": "<think>\nshort\n</think>\nPlain answer."}},
    "unparsable": {
        "message": {
            "role": "assistant",
            "content": '<tool_call>{"name": "read_file", "arguments": {"path": </tool_call>',
        }
    },
    "unknown-tool": {
        "message": {
            "role": "assistant",
            "content": '<tool_call>{"name": "delete_everything", "arguments": {}}</tool_call>',
        }
    },
}


def completion(model: str, message: dict[str, Any], finish_reason: str = "stop") -> dict[str, Any]:
    return {
        "id": f"chatcmpl-fake-{model}",
        "object": "chat.completion",
        "created": 1764763200,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
    }


class FakeUpstream(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, port: int) -> None:
        super().__init__(("127.0.0.1", port), _Handler)
        self.requests: list[dict[str, Any]] = []
        #: (model, "finished" | "aborted") for the slow scenarios
        self.events: list[tuple[str, str]] = []
        self.counters: dict[str, int] = {}
        self.lock = threading.Lock()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def reset(self) -> None:
        with self.lock:
            self.requests.clear()
            self.counters.clear()
            self.events.clear()


class _Handler(BaseHTTPRequestHandler):
    server: FakeUpstream
    protocol_version = "HTTP/1.1"

    def log_message(self, *args: Any) -> None:  # silence
        pass

    def _send(self, status: int, body: bytes, ctype: str = "application/json", extra: dict[str, str] | None = None):
        self.send_response(status)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(body)))
        self.send_header("x-upstream", "fake")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, obj: Any, extra: dict[str, str] | None = None) -> None:
        self._send(status, json.dumps(obj).encode(), extra=extra)

    def _body(self) -> bytes:
        n = int(self.headers.get("content-length") or 0)
        return self.rfile.read(n) if n else b""

    def _client_gone(self, seconds: float) -> bool:
        """Wait up to ``seconds``; True as soon as the client closes the connection."""
        deadline = time.time() + seconds
        while time.time() < deadline:
            readable, _, _ = select.select([self.connection], [], [], 0.05)
            if readable:
                try:
                    if self.connection.recv(1, socket.MSG_PEEK) == b"":
                        return True
                except OSError:
                    return True
        return False

    def do_DELETE(self) -> None:
        raw = self._body()
        self._json(200, {"method": "DELETE", "path": self.path, "body": raw.decode()})

    def do_GET(self) -> None:
        if self.path.startswith("/short"):
            # declares more bytes than it sends, then closes (review 3 L3)
            self.send_response(200)
            self.send_header("content-type", "text/plain")
            self.send_header("content-length", "1000")
            self.end_headers()
            self.wfile.write(b"only 17 bytes ...")
            self.wfile.flush()
            self.close_connection = True
            return
        if self.path.startswith("/cookie"):
            self._json(200, {"ok": True}, extra={"set-cookie": "session=abc123; Path=/"})
            return
        if self.path.startswith("/echo"):
            raw = self._body()
            self._json(
                200, {"method": "GET", "path": self.path, "headers": dict(self.headers.items()), "body": raw.decode()}
            )
            return
        if self.path.startswith("/v1/models"):
            self._json(200, {"object": "list", "data": [{"id": m, "object": "model"} for m in SCENARIOS]})
        elif self.path.startswith("/gzip"):
            body = gzip.compress(json.dumps({"compressed": True}).encode())
            self._send(200, body, extra={"content-encoding": "gzip"})
        else:
            self._json(404, {"error": {"message": f"no route {self.path}"}})

    def do_POST(self) -> None:
        raw = self._body()
        if self.path.startswith("/echo"):
            self._json(
                200,
                {"method": "POST", "path": self.path, "headers": dict(self.headers.items()), "body": raw.decode()},
            )
            return
        if not self.path.endswith("/chat/completions"):
            self._json(404, {"error": {"message": f"no route {self.path}"}})
            return
        try:
            req = json.loads(raw)
        except ValueError:
            self._json(400, {"error": {"message": "bad json"}})
            return
        with self.server.lock:
            self.server.requests.append(
                {"path": self.path, "headers": dict(self.headers.items()), "body": req, "raw": raw}
            )
            model = req.get("model", "")
            count = self.server.counters.get(model, 0) + 1
            self.server.counters[model] = count
        if model == "error-200":
            self._json(200, {"error": {"message": "model not loaded", "type": "invalid_request_error"}})
            return
        if model == "error-500":
            self._json(500, {"error": {"message": "model crashed", "type": "server_error"}})
            return
        if model == "slow":
            time.sleep(3)
        if model == "slow-500":
            time.sleep(1.5)
            self._json(500, {"error": {"message": "model crashed late", "type": "server_error"}})
            return
        if model == "slow-cancel":
            gone = self._client_gone(3)
            with self.server.lock:
                self.server.events.append((model, "aborted" if gone else "finished"))
            if gone:
                return
        if model == "stream-slow":
            self._slow_stream(model)
            return
        if model == "gzip-hermes":
            body = gzip.compress(json.dumps(completion(model, SCENARIOS["hermes"]["message"])).encode())
            self._send(200, body, extra={"content-encoding": "gzip"})
            return
        if model in ("surrogate", "surrogate-think"):
            # valid JSON holding a lone UTF-16 surrogate escape (review 3 L1)
            content = (
                b'<tool_call>{\\"name\\": \\"read_file\\", \\"arguments\\": {\\"path\\": \\"\\\\ud83d.txt\\"}}</tool_call>'
                if model == "surrogate"
                else b"<think>x</think>\\ud83d ok"
            )
            body = (
                b'{"id":"chatcmpl-s","object":"chat.completion","created":1,"model":"s","choices":[{"index":0,'
                b'"message":{"role":"assistant","content":"' + content + b'"},"finish_reason":"stop"}]}'
            )
            self._send(200, body)
            return
        if model == "qwen-xml-crlf":
            # raw bytes with JSON-escaped CRLF line endings, as a server would send them
            body = (
                b'{"id":"chatcmpl-crlf","object":"chat.completion","created":1,"model":"qwen-xml-crlf",'
                b'"choices":[{"index":0,"message":{"role":"assistant","content":"I\'ll run it.\\r\\n'
                b"<tool_call>\\r\\n<function=run_command>\\r\\n<parameter=command>\\r\\ndir\\r\\n"
                b'</parameter>\\r\\n</function>\\r\\n</tool_call>"},"finish_reason":"stop"}]}'
            )
            self._send(200, body)
            return
        if model == "plain-compact":
            # compact separators and \u escapes: only a byte-for-byte relay keeps them
            msg = {"role": "assistant", "content": "Caf\u00e9 is spelled with an accent."}
            self._send(200, json.dumps(completion(model, msg), separators=(",", ":")).encode())
            return
        if model == "json-array":
            self._send(200, b"[1, 2]")
            return
        if model.startswith("deep-"):
            # a Hermes call plus an extra field nested N levels deep (review 5 L1)
            depth = int(model.removeprefix("deep-"))
            body = json.dumps(completion(model, SCENARIOS["hermes"]["message"]))
            body = body[:-1] + ', "x_deep": ' + "[" * depth + "]" * depth + "}"
            self._send(200, body.encode())
            return
        if model == "exact-numbers":
            # native object arguments whose numbers do not survive float() (review 5 L8)
            body = (
                b'{"id":"chatcmpl-n","object":"chat.completion","created":1,"model":"exact-numbers",'
                b'"choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1",'
                b'"type":"function","function":{"name":"run_command","arguments":{"command":"ls","ratio":'
                b"12345678901234567890.123,"
                b'"timeout_seconds":"30"}}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":1E1,'
                b'"completion_tokens":2,"total_tokens":12}}'
            )
            self._send(200, body)
            return
        if model.startswith("big-write-"):
            # a Hermes write_file whose content is N megabytes (review 4 M1)
            self._send(200, big_write_body(int(model.removeprefix("big-write-"))))
            return
        if model == "empty-then-call":
            msg = {"role": "assistant", "content": ""} if count == 1 else SCENARIOS["hermes"]["message"]
            self._json(200, completion(model, msg))
            return
        if model == "sse-anyway" or (req.get("stream") and not req.get("tools")):
            self._stream(model, HERMES_CALL if model == "sse-anyway" else "Hello there")
            return
        scenario = SCENARIOS.get(model) or SCENARIOS.get(model.removeprefix("slow-")) or SCENARIOS["plain"]
        self._json(
            200, completion(model, json.loads(json.dumps(scenario["message"])), scenario.get("finish_reason", "stop"))
        )

    def _slow_stream(self, model: str) -> None:
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        try:
            for i in range(30):
                chunk = {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": f"{i} "}}]}
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                self.wfile.flush()
                if self._client_gone(0.1):
                    raise BrokenPipeError
            self.wfile.write(b"data: [DONE]\n\n")
            outcome = "finished"
        except (BrokenPipeError, ConnectionResetError):
            outcome = "aborted"
        self.close_connection = True
        with self.server.lock:
            self.server.events.append((model, outcome))

    def _stream(self, model: str, text: str) -> None:
        chunks = []
        base = {"id": "chatcmpl-fake-stream", "object": "chat.completion.chunk", "created": 1764763200, "model": model}
        chunks.append(
            dict(base, choices=[{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
        )
        for i in range(0, len(text), 7):
            chunks.append(
                dict(base, choices=[{"index": 0, "delta": {"content": text[i : i + 7]}, "finish_reason": None}])
            )
        chunks.append(dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]))
        body = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks) + b"data: [DONE]\n\n"
        self._send(200, body, ctype="text/event-stream")


_BIG: dict[int, bytes] = {}


def big_write_body(megabytes: int) -> bytes:
    """A reply with one Hermes write_file call of ``megabytes`` MB (built once)."""
    if megabytes not in _BIG:
        line = "    total += item.price * item.quantity  # invented line\n"
        content = (line * (megabytes * 1_000_000 // len(line) + 1))[: megabytes * 1_000_000]
        call = json.dumps({"name": "write_file", "arguments": {"path": "big.py", "content": content}})
        msg = {"role": "assistant", "content": f"<tool_call>\n{call}\n</tool_call>"}
        _BIG[megabytes] = json.dumps(completion(f"big-write-{megabytes}", msg)).encode()
    return _BIG[megabytes]


def start(port_range: range = range(47250, 47300)) -> FakeUpstream:
    """Start a fake upstream on the first free port in ``port_range`` (background thread)."""
    last: OSError | None = None
    for port in port_range:
        try:
            server = FakeUpstream(port)
        except OSError as exc:
            last = exc
            continue
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server
    raise RuntimeError(f"no free port in {port_range}: {last}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="fake OpenAI-compatible upstream for toolfix demos")
    ap.add_argument("--port", type=int, default=47250)
    a = ap.parse_args()
    srv = start(range(a.port, a.port + 1))
    print(f"fake upstream on {srv.url} (models: {', '.join(SCENARIOS)})", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
