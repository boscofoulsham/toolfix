"""The proxy: a small ASGI app in front of an OpenAI-compatible server.

Every request is forwarded to the upstream unchanged. ``POST
.../chat/completions`` requests that define tools get special handling: the
upstream response is read in full, repaired with :func:`repair_response`, and
returned as JSON, or re-emitted as server-sent events when the client asked
for a stream. Everything else (other paths, requests without tools) streams
through byte for byte.

Dependencies: ``httpx`` is the upstream client (async, streaming, timeouts);
``uvicorn`` runs the app. No framework is used; the ASGI surface needed here
is small.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, TextIO
from urllib.parse import urlsplit

import httpx

from . import __version__
from .repair import Options, Outcome, is_tool_request, repair_response
from .sse import assemble_stream, completion_to_chunks, encode_events

__all__ = ["ProxyConfig", "Stats", "ToolfixApp", "upstream_url"]

# Headers that describe a single hop and must not be forwarded.
_HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


@dataclass
class ProxyConfig:
    upstream: str
    retries: int = 1
    strip_think: bool = True
    strict_schema: bool = False
    log_content: bool = False
    quiet: bool = False
    timeout: float = 600.0
    log_stream: TextIO | None = None


@dataclass
class Stats:
    started: float = field(default_factory=time.time)
    requests: int = 0
    passthrough: int = 0
    chat_completions: int = 0
    tool_requests: int = 0
    repaired: int = 0
    normalised: int = 0
    unparsed: int = 0
    think_stripped: int = 0
    retries: int = 0
    empty_after_retries: int = 0
    upstream_errors: int = 0
    streams_reemitted: int = 0
    formats: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "started"}
        d["uptime_seconds"] = round(time.time() - self.started, 1)
        d["version"] = __version__
        return d


def upstream_url(base: str, path: str, query: str = "") -> str:
    """Join the upstream base URL and an incoming path.

    ``--upstream http://host:11434`` and ``--upstream http://host:11434/v1``
    both work with clients that call ``/v1/chat/completions``: a repeated
    ``/v1`` is collapsed.
    """
    base = base.rstrip("/")
    base_path = urlsplit(base).path
    if base_path.endswith("/v1") and (path == "/v1" or path.startswith("/v1/")):
        path = path[3:]
    url = base + path
    if query:
        url += "?" + query
    return url


def _filter_headers(headers: list[tuple[bytes, bytes]], drop: set[str]) -> list[tuple[str, str]]:
    out = []
    for k, v in headers:
        key = k.decode("latin-1")
        if key.lower() in _HOP_BY_HOP or key.lower() in drop:
            continue
        out.append((key, v.decode("latin-1")))
    return out


def _safe(value: Any) -> str:
    """Model names come from the client: print them without control characters."""
    text = str(value)[:120]
    return "".join(ch if ch.isprintable() and ch != " " else "?" for ch in text) or "?"


def _error_body(status: int, message: str, kind: str) -> tuple[int, bytes]:
    body = {"error": {"message": message, "type": kind, "code": status}}
    return status, json.dumps(body).encode()


class ToolfixApp:
    """ASGI application. Create one per upstream."""

    def __init__(self, config: ProxyConfig, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.config = config
        self.stats = Stats()
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self.options = Options(strip_think=config.strip_think, strict_schema=config.strict_schema)

    # -- plumbing --------------------------------------------------------------
    def _log(self, line: str) -> None:
        if self.config.quiet:
            return
        stream = self.config.log_stream or sys.stderr
        print(f"toolfix: {line}", file=stream, flush=True)

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            t = self.config.timeout
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(t, connect=min(t, 10.0)),
                transport=self._transport,
                follow_redirects=False,
                trust_env=False,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "lifespan":
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif message["type"] == "lifespan.shutdown":
                    await self.aclose()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] != "http":
            return
        started = time.monotonic()
        self.stats.requests += 1
        method = scope["method"]
        path = scope["path"]
        if method == "GET" and path.rstrip("/") == "/toolfix/stats":
            await self._send_json(send, 200, self.stats.as_dict())
            return
        if method == "POST" and path.rstrip("/").endswith("/chat/completions"):
            body = await self._read_body(receive)
            await self._chat(scope, body, send, started)
            return
        await self._passthrough(scope, receive, send, started)

    async def _read_body(self, receive: Any) -> bytes:
        chunks = []
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                break
            chunks.append(message.get("body", b""))
            if not message.get("more_body"):
                break
        return b"".join(chunks)

    async def _send(self, send: Any, status: int, headers: list[tuple[str, str]], body: bytes) -> None:
        raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers]
        await send({"type": "http.response.start", "status": status, "headers": raw_headers})
        await send({"type": "http.response.body", "body": body})

    async def _send_json(self, send: Any, status: int, obj: Any, extra: list[tuple[str, str]] | None = None) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode()
        headers = [("content-type", "application/json"), ("content-length", str(len(body)))]
        await self._send(send, status, headers + (extra or []), body)

    def _url(self, scope: dict[str, Any]) -> str:
        return upstream_url(self.config.upstream, scope["path"], scope.get("query_string", b"").decode("latin-1"))

    def _upstream_error(self, exc: Exception) -> tuple[int, bytes]:
        self.stats.upstream_errors += 1
        if isinstance(exc, httpx.TimeoutException):
            return _error_body(504, f"toolfix: upstream timed out ({type(exc).__name__})", "upstream_timeout")
        if isinstance(exc, httpx.ConnectError):
            return _error_body(
                502, f"toolfix: could not connect to upstream {self.config.upstream}", "upstream_unreachable"
            )
        return _error_body(502, f"toolfix: upstream request failed ({type(exc).__name__})", "upstream_error")

    # -- pass-through ----------------------------------------------------------
    async def _passthrough(self, scope: dict[str, Any], receive: Any, send: Any, started: float) -> None:
        self.stats.passthrough += 1
        # Content-Length is kept so the body is streamed with a known length
        # instead of chunked encoding, which some model servers do not accept.
        headers = _filter_headers(scope["headers"], {"host", "expect"})

        async def body_iter() -> AsyncIterator[bytes]:
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                chunk = message.get("body", b"")
                if chunk:
                    yield chunk
                if not message.get("more_body"):
                    return

        has_body = scope["method"] not in ("GET", "HEAD", "OPTIONS", "DELETE")
        req = self.client.build_request(
            scope["method"], self._url(scope), headers=headers, content=body_iter() if has_body else None
        )
        try:
            resp = await self.client.send(req, stream=True)
        except httpx.HTTPError as exc:
            status, body = self._upstream_error(exc)
            await self._send(send, status, [("content-type", "application/json")], body)
            self._log(
                f"{status} {scope['method']} {scope['path']} upstream error: {json.loads(body)['error']['message']}"
            )
            return
        try:
            out_headers = _filter_headers(resp.headers.raw, set())
            raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in out_headers]
            await send({"type": "http.response.start", "status": resp.status_code, "headers": raw_headers})
            async for chunk in resp.aiter_raw():
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
            await send({"type": "http.response.body", "body": b""})
        except httpx.HTTPError as exc:
            self.stats.upstream_errors += 1
            self._log(f"{scope['method']} {scope['path']} upstream stream broke: {type(exc).__name__}")
            await send({"type": "http.response.body", "body": b""})
        finally:
            await resp.aclose()
        ms = int((time.monotonic() - started) * 1000)
        self._log(f"{resp.status_code} {scope['method']} {scope['path']} passthrough {ms}ms")

    # -- chat completions ------------------------------------------------------
    async def _chat(self, scope: dict[str, Any], body: bytes, send: Any, started: float) -> None:
        self.stats.chat_completions += 1
        try:
            request = json.loads(body) if body else None
        except (ValueError, RecursionError):
            request = None
        if not is_tool_request(request):
            await self._forward_buffered_body(scope, body, send, started, request)
            return
        self.stats.tool_requests += 1
        wants_stream = bool(request.get("stream"))
        include_usage = bool((request.get("stream_options") or {}).get("include_usage")) if wants_stream else False
        upstream_req = dict(request)
        if wants_stream:
            upstream_req["stream"] = False
            # vLLM rejects stream_options on non-streaming requests.
            upstream_req.pop("stream_options", None)
        payload = json.dumps(upstream_req).encode()
        headers = _filter_headers(scope["headers"], {"host", "content-length", "accept-encoding"})
        headers = [(k, v) for k, v in headers if k.lower() != "accept"] + [("accept", "application/json")]
        model = _safe(request.get("model", "?"))
        attempts = 0
        outcome: Outcome | None = None
        while True:
            attempts += 1
            try:
                resp = await self.client.post(self._url(scope), content=payload, headers=headers)
            except httpx.HTTPError as exc:
                status, err = self._upstream_error(exc)
                await self._send(send, status, [("content-type", "application/json")], err)
                self._log(
                    f"{status} POST {scope['path']} model={model} upstream error: {json.loads(err)['error']['message']}"
                )
                return
            if resp.status_code >= 400:
                self.stats.upstream_errors += 1
                await self._relay(send, resp)
                ms = int((time.monotonic() - started) * 1000)
                self._log(f"{resp.status_code} POST {scope['path']} model={model} upstream error passed through {ms}ms")
                return
            ctype = resp.headers.get("content-type", "")
            try:
                data = assemble_stream(resp.content) if "text/event-stream" in ctype else json.loads(resp.content)
            except (ValueError, RecursionError):
                await self._relay(send, resp)
                self._log(
                    f"{resp.status_code} POST {scope['path']} model={model} non-JSON upstream body passed through"
                )
                return
            outcome = repair_response(request, data, self.options)
            if self.config.log_content:
                self._log_content(data, outcome)
            if outcome.empty and attempts <= self.config.retries:
                self.stats.retries += 1
                self._log(
                    f"POST {scope['path']} model={model} empty response, retrying ({attempts}/{self.config.retries})"
                )
                continue
            break
        assert outcome is not None
        if outcome.empty:
            self.stats.empty_after_retries += 1
        self._count(outcome)
        extra = [("x-toolfix", outcome.header() or "skipped")]
        if outcome.formats:
            extra.append(("x-toolfix-format", ",".join(outcome.formats)))
        if attempts > 1:
            extra.append(("x-toolfix-retries", str(attempts - 1)))
        keep = [
            (k, v) for k, v in _filter_headers(resp.headers.raw, {"content-length", "content-encoding", "content-type"})
        ]
        result = outcome.response
        if wants_stream:
            self.stats.streams_reemitted += 1
            if isinstance(result, dict) and isinstance(result.get("choices"), list):
                body_out = encode_events(completion_to_chunks(result, include_usage))
            else:
                # Not a completion (for example {"error": ...} with status 200):
                # send it as one event so the client's SDK can raise it.
                body_out = encode_events([result])
            hdrs = keep + [("content-type", "text/event-stream; charset=utf-8"), ("cache-control", "no-cache")]
            await self._send(send, resp.status_code, hdrs + extra + [("content-length", str(len(body_out)))], body_out)
        else:
            body_out = json.dumps(result, ensure_ascii=False).encode()
            hdrs = keep + [("content-type", "application/json"), ("content-length", str(len(body_out)))]
            await self._send(send, resp.status_code, hdrs + extra, body_out)
        ms = int((time.monotonic() - started) * 1000)
        what = outcome.status
        if outcome.formats:
            what += f" format={','.join(outcome.formats)}"
        if outcome.calls:
            what += f" calls={outcome.calls}"
        if outcome.empty:
            what += " empty"
        stream_note = "yes" if wants_stream else "no"
        self._log(
            f"{resp.status_code} POST {scope['path']} model={model} stream={stream_note} "
            f"{what} retries={attempts - 1} {ms}ms"
        )

    def _count(self, outcome: Outcome) -> None:
        if outcome.status == "repaired":
            self.stats.repaired += 1
            for f in outcome.formats:
                self.stats.formats[f] = self.stats.formats.get(f, 0) + 1
        elif outcome.status == "normalised":
            self.stats.normalised += 1
        elif outcome.status == "unparsed":
            self.stats.unparsed += 1
        elif outcome.status == "think-stripped":
            self.stats.think_stripped += 1

    def _log_content(self, original: Any, outcome: Outcome) -> None:
        def contents(resp: Any) -> list[Any]:
            if not isinstance(resp, dict):
                return []
            return [(c.get("message") or {}).get("content") for c in resp.get("choices") or [] if isinstance(c, dict)]

        self._log(f"content before: {json.dumps(contents(original), ensure_ascii=False)}")
        if outcome.changed:
            after = outcome.response
            calls = [
                (c.get("message") or {}).get("tool_calls") for c in after.get("choices") or [] if isinstance(c, dict)
            ]
            self._log(f"content after: {json.dumps(contents(after), ensure_ascii=False)}")
            self._log(f"tool_calls after: {json.dumps(calls, ensure_ascii=False)}")
        for note in outcome.notes:
            self._log(f"note: {note}")

    async def _relay(self, send: Any, resp: httpx.Response) -> None:
        """Send a fully read upstream response back as-is (decoded body)."""
        headers = _filter_headers(resp.headers.raw, {"content-length", "content-encoding"})
        body = resp.content
        await self._send(send, resp.status_code, headers + [("content-length", str(len(body)))], body)

    async def _forward_buffered_body(
        self, scope: dict[str, Any], body: bytes, send: Any, started: float, request: Any
    ) -> None:
        """Requests without tools: forward and stream the reply back untouched."""
        self.stats.passthrough += 1
        headers = _filter_headers(scope["headers"], {"host", "content-length"})
        req = self.client.build_request("POST", self._url(scope), headers=headers, content=body)
        try:
            resp = await self.client.send(req, stream=True)
        except httpx.HTTPError as exc:
            status, err = self._upstream_error(exc)
            await self._send(send, status, [("content-type", "application/json")], err)
            self._log(f"{status} POST {scope['path']} upstream error: {json.loads(err)['error']['message']}")
            return
        try:
            out_headers = _filter_headers(resp.headers.raw, set())
            raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in out_headers]
            await send({"type": "http.response.start", "status": resp.status_code, "headers": raw_headers})
            async for chunk in resp.aiter_raw():
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
            await send({"type": "http.response.body", "body": b""})
        except httpx.HTTPError as exc:
            self.stats.upstream_errors += 1
            self._log(f"POST {scope['path']} upstream stream broke: {type(exc).__name__}")
            await send({"type": "http.response.body", "body": b""})
        finally:
            await resp.aclose()
        ms = int((time.monotonic() - started) * 1000)
        model = _safe(request.get("model", "?")) if isinstance(request, dict) else "?"
        self._log(f"{resp.status_code} POST {scope['path']} model={model} no tools, passthrough {ms}ms")
