"""The proxy: a small ASGI app in front of an OpenAI-compatible server.

Every request is forwarded to the upstream with its method, path, query,
body and headers (minus ``Host`` and hop-by-hop headers). ``POST
.../chat/completions`` requests that define tools get special handling: the
upstream response is read in full, repaired with :func:`repair_response`, and
returned as JSON, or re-emitted as server-sent events when the client asked
for a stream. Everything else (other paths, requests without tools) streams
through byte for byte. If the client disconnects, the upstream request is
cancelled so the model server stops generating.

Dependencies: ``httpx`` is the upstream client (async, streaming, timeouts);
``uvicorn`` runs the app. No framework is used; the ASGI surface needed here
is small.
"""

from __future__ import annotations

import asyncio
import contextlib
import http.cookiejar
import json
import os
import sys
import time
from collections.abc import AsyncIterator, Awaitable
from dataclasses import dataclass, field
from typing import Any, TextIO, TypeVar
from urllib.parse import urlsplit

import httpx

from . import __version__
from .repair import Options, Outcome
from .sse import encode_events
from .worker import (
    Offload,
    PreparedRequest,
    ReplyJob,
    ReplyResult,
    dump_json,
    prepare_request,
    raw_event,
    release_memory,
)

__all__ = ["ProxyConfig", "Stats", "ToolfixApp", "upstream_url"]

T = TypeVar("T")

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
    reasoning: str = "leading"
    strict_schema: bool = False
    log_content: bool = False
    quiet: bool = False
    timeout: float = 600.0
    #: seconds between SSE keep-alive comments while a streaming tool request
    #: is being buffered (0 disables them)
    keepalive: float = 10.0
    log_stream: TextIO | None = None
    #: upstream replies of at least this many bytes are decoded, repaired and
    #: re-encoded in a worker process, so they cannot hold up other requests
    #: (see worker.py); smaller ones in a thread. Negative: never use processes.
    #: Request bodies of this size are decoded in a worker process too.
    offload_bytes: int = 256 * 1024
    #: a worker process that handled a body of at least this size is replaced
    #: afterwards, which returns the memory that body needed
    recycle_bytes: int = 4 * 1024 * 1024
    #: start the worker processes when the server starts (``toolfix serve``)
    warm_workers: bool = False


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
    client_disconnects: int = 0
    #: replies decoded, repaired and encoded in a worker process (large ones)
    offloaded: int = 0
    #: request bodies decoded in a worker process (large ones)
    offloaded_requests: int = 0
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


class _NoCookies(http.cookiejar.DefaultCookiePolicy):
    """Never store or send cookies: each client's Cookie header passes through as-is."""

    def set_ok(self, cookie: http.cookiejar.Cookie, request: Any) -> bool:
        return False

    def return_ok(self, cookie: http.cookiejar.Cookie, request: Any) -> bool:
        return False


async def _wait_disconnect(receive: Any, ready: asyncio.Event | None = None) -> None:
    """Return when the client goes away (after the request body was read)."""
    if ready is not None:
        await ready.wait()
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            return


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
        #: requests being handled right now (including their final log line)
        self.in_flight = 0
        #: a large body went through: return freed memory once nothing is in flight
        self._trim_due = False
        self.options = Options(
            strip_think=config.strip_think, strict_schema=config.strict_schema, reasoning=config.reasoning
        )
        self.offload = Offload(config.offload_bytes, recycle_bytes=config.recycle_bytes, log=self._log)

    # -- plumbing --------------------------------------------------------------
    def _log(self, line: str) -> None:
        if self.config.quiet:
            return
        stream = self.config.log_stream or sys.stderr
        # Model text can hold lone surrogates; never let logging fail a request.
        line = line.encode("utf-8", "backslashreplace").decode("utf-8")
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
                # No shared cookie jar: a Set-Cookie from the upstream must not
                # leak into other clients' requests.
                cookies=http.cookiejar.CookieJar(policy=_NoCookies()),
            )
            # No default headers either (User-Agent, Accept, Accept-Encoding):
            # requests reach the upstream with the client's own headers.
            for name in list(self._client.headers.keys()):
                del self._client.headers[name]
        return self._client

    async def aclose(self) -> None:
        await self.offload.aclose()
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _guard(self, work: Awaitable[None], receive: Any, ready: asyncio.Event | None = None) -> bool:
        """Run ``work``; cancel it if the client disconnects first.

        Cancelling closes the upstream connection, which makes Ollama, vLLM
        and llama.cpp stop generating. Returns False if the client went away.
        """
        task = asyncio.ensure_future(work)
        watch = asyncio.ensure_future(_wait_disconnect(receive, ready))
        try:
            done, _ = await asyncio.wait({task, watch}, return_when=asyncio.FIRST_COMPLETED)
            if task in done:
                task.result()
                return True
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            self.stats.client_disconnects += 1
            return False
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            watch.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await watch

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "lifespan":
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    if self.config.warm_workers:
                        self.offload.warm()
                    await send({"type": "lifespan.startup.complete"})
                elif message["type"] == "lifespan.shutdown":
                    await self.aclose()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] != "http":
            return
        self.in_flight += 1
        try:
            await self._handle(scope, receive, send)
        finally:
            self.in_flight -= 1
            if self._trim_due and self.in_flight == 0:
                self._trim_due = False
                await asyncio.to_thread(release_memory)

    async def _handle(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        started = time.monotonic()
        self.stats.requests += 1
        method = scope["method"]
        path = scope["path"]
        if method == "GET" and path.rstrip("/") == "/toolfix/stats":
            await self._send_json(send, 200, self.stats.as_dict())
            return
        if method == "POST" and path.rstrip("/").endswith("/chat/completions"):
            body = await self._read_body(receive)
            finished = await self._guard(self._chat(scope, body, send, started), receive)
        else:
            ready = asyncio.Event()
            finished = await self._guard(self._passthrough(scope, receive, send, started, ready), receive, ready)
        if not finished:
            ms = int((time.monotonic() - started) * 1000)
            self._log(f"--- {method} {path} client disconnected, upstream request cancelled {ms}ms")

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

    async def _send(
        self, send: Any, status: int, headers: list[tuple[str, str]], body: bytes, log: str | None = None
    ) -> None:
        """Send a whole response. ``log`` is written before the body goes out,
        so the line exists by the time the client has the response."""
        raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers]
        await send({"type": "http.response.start", "status": status, "headers": raw_headers})
        if log:
            self._log(log)
        await send({"type": "http.response.body", "body": body})

    async def _send_json(self, send: Any, status: int, obj: Any, extra: list[tuple[str, str]] | None = None) -> None:
        body = dump_json(obj)
        headers = [("content-type", "application/json"), ("content-length", str(len(body)))]
        await self._send(send, status, headers + (extra or []), body)

    def _url(self, scope: dict[str, Any]) -> str:
        return upstream_url(self.config.upstream, scope["path"], scope.get("query_string", b"").decode("latin-1"))

    def _upstream_error(self, exc: Exception) -> tuple[int, bytes, str]:
        """Map an upstream failure to ``(status, json_body, log_message)``."""
        self.stats.upstream_errors += 1
        if isinstance(exc, httpx.TimeoutException):
            status, kind, msg = 504, "upstream_timeout", f"upstream timed out ({type(exc).__name__})"
        elif isinstance(exc, httpx.ConnectError):
            status, kind, msg = 502, "upstream_unreachable", f"could not connect to upstream {self.config.upstream}"
        else:
            status, kind, msg = 502, "upstream_error", f"upstream request failed ({type(exc).__name__})"
        _, body = _error_body(status, f"toolfix: {msg}", kind)
        return status, body, msg

    async def _stream_back(self, send: Any, resp: httpx.Response, label: str, started: float, suffix: str) -> None:
        """Relay a streamed upstream response byte for byte (raw, still encoded).

        The log line is written before the final (empty) body message. If the
        upstream breaks off mid-body, the response is left incomplete so the
        server closes the connection and the client sees a truncated body.
        """
        pending = b""
        try:
            out_headers = _filter_headers(resp.headers.raw, set())
            raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in out_headers]
            await send({"type": "http.response.start", "status": resp.status_code, "headers": raw_headers})
            # Hold back one chunk so the log line can be written before the
            # last bytes go out (a client with a Content-Length is done then).
            async for chunk in resp.aiter_raw():
                if pending:
                    await send({"type": "http.response.body", "body": pending, "more_body": True})
                pending = chunk
        except httpx.HTTPError as exc:
            self.stats.upstream_errors += 1
            self._log(f"{resp.status_code} {label} upstream stream broke: {type(exc).__name__}")
            if pending:
                await send({"type": "http.response.body", "body": pending, "more_body": True})
            return
        finally:
            await resp.aclose()
        ms = int((time.monotonic() - started) * 1000)
        self._log(f"{resp.status_code} {label} {suffix} {ms}ms")
        await send({"type": "http.response.body", "body": pending})

    # -- pass-through ----------------------------------------------------------
    async def _passthrough(
        self, scope: dict[str, Any], receive: Any, send: Any, started: float, ready: asyncio.Event
    ) -> None:
        self.stats.passthrough += 1
        # Content-Length is kept so the body is streamed with a known length
        # instead of chunked encoding, which some model servers do not accept.
        headers = _filter_headers(scope["headers"], {"host", "expect"})
        lowered = {k.lower(): v for k, v in headers}
        # Forward a body whenever the client sent one, whatever the method.
        has_body = lowered.get("content-length", "0") not in ("", "0") or any(
            k.lower() == b"transfer-encoding" for k, _ in scope["headers"]
        )

        async def body_iter() -> AsyncIterator[bytes]:
            try:
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return
                    chunk = message.get("body", b"")
                    if chunk:
                        yield chunk
                    if not message.get("more_body"):
                        return
            finally:
                ready.set()

        if not has_body:
            ready.set()
            headers = [(k, v) for k, v in headers if k.lower() != "content-length"]
        label = f"{scope['method']} {scope['path']}"
        try:
            req = self.client.build_request(
                scope["method"], self._url(scope), headers=headers, content=body_iter() if has_body else None
            )
            resp = await self.client.send(req, stream=True)
        except Exception as exc:  # httpx errors, bad header values, protocol errors
            status, body, msg = self._upstream_error(exc)
            line = f"{status} {label} upstream error: {msg}"
            await self._send(send, status, [("content-type", "application/json")], body, log=line)
            return
        await self._stream_back(send, resp, label, started, "passthrough")

    # -- chat completions ------------------------------------------------------
    async def _chat(self, scope: dict[str, Any], body: bytes, send: Any, started: float) -> None:
        self.stats.chat_completions += 1
        if len(body) >= self.config.recycle_bytes:
            self._trim_due = True
        # Decoding the request is CPU work too: a large body is decoded in a
        # worker process, and only the keys toolfix needs come back.
        try:
            info: PreparedRequest = await self.offload.call(prepare_request, body, len(body))
        except Exception:  # the worker failed: forward the request untouched
            info = PreparedRequest(None)
        if info.worker_pid != os.getpid():
            self.stats.offloaded_requests += 1
        request = info.request
        if not info.tool or request is None:
            await self._forward_buffered_body(scope, body, send, started, request)
            return
        self.stats.tool_requests += 1
        wants_stream = info.wants_stream
        include_usage = info.include_usage
        # The client's own bytes; for a stream, with only "stream" and
        # "stream_options" rewritten (see worker.prepare_request).
        payload = body if info.payload is None else info.payload
        headers = _filter_headers(scope["headers"], {"host", "content-length", "accept-encoding", "accept"})
        headers += [("accept", "application/json"), ("accept-encoding", "identity")]
        model = _safe(request.get("model", "?"))
        stream = _SSEWriter(send, self.config.keepalive if wants_stream else 0, self._log)
        # A streaming client gets keep-alives instead of a read timeout; the
        # request still ends if the client disconnects.
        timeout = httpx.Timeout(None, connect=10.0) if stream.keepalive else None
        attempts = 0
        usages: list[Any] = []
        outcome: Outcome | None = None
        done = None
        while True:
            attempts += 1
            try:
                resp = await stream.wait(self._post(scope, payload, headers, timeout))
            except httpx.HTTPError as exc:
                status, err, msg = self._upstream_error(exc)
                await stream.finish_error(
                    status,
                    err,
                    [("content-type", "application/json")],
                    log=f"{status} POST {scope['path']} model={model} upstream error: {msg}",
                )
                return
            if resp.status_code >= 400:
                self.stats.upstream_errors += 1
                ms = int((time.monotonic() - started) * 1000)
                await stream.finish_error(
                    resp.status_code,
                    resp.content,
                    self._relay_headers(resp),
                    log=f"{resp.status_code} POST {scope['path']} model={model} upstream error passed through {ms}ms",
                )
                return
            ctype = resp.headers.get("content-type", "")
            if len(resp.content) >= self.config.recycle_bytes:
                self._trim_due = True
            # Decoding, repairing and encoding are CPU work: done off the
            # event loop (a worker process for large replies), so one large
            # reply does not stall other proxied requests.
            job = ReplyJob(
                request=request,
                content=resp.content,
                sse="text/event-stream" in ctype,
                options=self.options,
                wants_stream=wants_stream,
                include_usage=include_usage,
                attempt=attempts,
                usages=list(usages),
                retry_if_empty=attempts <= self.config.retries,
                log_content=self.config.log_content,
            )
            try:
                done = await stream.wait(self.offload.run(job))
            except Exception as exc:
                # The worker could not finish (it raised, or the pool is
                # shutting down): pass the reply on unchanged, never a 500.
                done = _unprocessed_result(job, exc)
            if not done.parsed:
                await stream.finish_error(
                    resp.status_code,
                    resp.content,
                    self._relay_headers(resp),
                    log=f"{resp.status_code} POST {scope['path']} model={model} non-JSON upstream body passed through",
                )
                return
            if done.worker_pid != os.getpid():
                self.stats.offloaded += 1
            usages.append(done.usage)
            outcome = done.outcome
            for line in done.log_lines:
                self._log(line)
            if done.retry:
                self.stats.retries += 1
                self._log(
                    f"POST {scope['path']} model={model} empty response, retrying ({attempts}/{self.config.retries})"
                )
                continue
            break
        assert outcome is not None and done is not None
        if outcome.empty:
            self.stats.empty_after_retries += 1
        self._count(outcome)
        extra = [("x-toolfix", outcome.header() or "skipped")]
        if outcome.formats:
            extra.append(("x-toolfix-format", ",".join(outcome.formats)))
        if attempts > 1:
            extra.append(("x-toolfix-retries", str(attempts - 1)))
        keep = _filter_headers(resp.headers.raw, {"content-length", "content-encoding", "content-type"})
        what = outcome.status
        if outcome.formats:
            what += f" format={','.join(outcome.formats)}"
        if outcome.calls:
            what += f" calls={outcome.calls}"
        if outcome.empty:
            what += " empty"
        if outcome.error:
            what += f" error={outcome.error.split(':', 1)[0]}"
        stream_note = "yes" if wants_stream else "no"
        ms = int((time.monotonic() - started) * 1000)
        line = (
            f"{resp.status_code} POST {scope['path']} model={model} stream={stream_note} "
            f"{what} retries={attempts - 1} {ms}ms"
        )
        if wants_stream:
            self.stats.streams_reemitted += 1
            body_out = done.body or b""
            hdrs = keep + [("content-type", "text/event-stream; charset=utf-8"), ("cache-control", "no-cache")]
            await stream.finish(resp.status_code, hdrs + extra, body_out, log=line)
        else:
            if done.body is None:
                # Nothing to repair: the upstream body, byte for byte.
                body_out = resp.content
                ctype_out = resp.headers.get("content-type", "application/json")
            else:
                body_out = done.body
                ctype_out = "application/json"
            hdrs = keep + [("content-type", ctype_out), ("content-length", str(len(body_out)))]
            await self._send(send, resp.status_code, hdrs + extra, body_out, log=line)

    async def _post(
        self, scope: dict[str, Any], payload: bytes, headers: list[tuple[str, str]], timeout: httpx.Timeout | None
    ) -> httpx.Response:
        content: Any = payload
        if len(payload) > _UPLOAD_CHUNK:
            # Hand a large body to httpx in pieces: given as one bytes object it
            # is joined and copied in single long calls on the event loop. The
            # explicit Content-Length keeps httpx from using chunked encoding.
            headers = [*headers, ("content-length", str(len(payload)))]
            content = _chunks(payload)
        if timeout is None:
            return await self.client.post(self._url(scope), content=content, headers=headers)
        return await self.client.post(self._url(scope), content=content, headers=headers, timeout=timeout)

    @staticmethod
    def _relay_headers(resp: httpx.Response) -> list[tuple[str, str]]:
        return _filter_headers(resp.headers.raw, {"content-length", "content-encoding"})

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

    async def _forward_buffered_body(
        self, scope: dict[str, Any], body: bytes, send: Any, started: float, request: Any
    ) -> None:
        """Requests without tools: forward and stream the reply back untouched."""
        self.stats.passthrough += 1
        headers = _filter_headers(scope["headers"], {"host", "content-length"})
        label = f"POST {scope['path']}"
        try:
            req = self.client.build_request("POST", self._url(scope), headers=headers, content=body)
            resp = await self.client.send(req, stream=True)
        except Exception as exc:  # httpx errors, bad header values, protocol errors
            status, err, msg = self._upstream_error(exc)
            await self._send(
                send, status, [("content-type", "application/json")], err, log=f"{status} {label} upstream error: {msg}"
            )
            return
        model = _safe(request.get("model", "?")) if isinstance(request, dict) else "?"
        await self._stream_back(send, resp, label, started, f"model={model} no tools, passthrough")


_UPLOAD_CHUNK = 256 * 1024


async def _chunks(data: bytes) -> AsyncIterator[bytes]:
    for i in range(0, len(data), _UPLOAD_CHUNK):
        yield data[i : i + _UPLOAD_CHUNK]


def _unprocessed_result(job: ReplyJob, exc: BaseException) -> ReplyResult:
    """The reply unchanged, marked ``unparsed``: built without decoding it."""
    name = type(exc).__name__
    outcome = Outcome(
        response=None,  # type: ignore[arg-type]
        status="unparsed",
        notes=[f"toolfix could not process this reply ({name}); left as the server sent it"],
        error=f"{name}: {exc}"[:500],
    )
    body = None
    if job.wants_stream:
        body = job.content if job.sse else raw_event(job.content)
    return ReplyResult(parsed=True, outcome=outcome, body=body)


class _SSEWriter:
    """Sends SSE keep-alive comments while a streaming tool request is buffered.

    Before the first keep-alive nothing is sent, so the response keeps the
    upstream status and the ``x-toolfix`` headers. After it, the status is
    200 and an upstream error arrives as one ``data: {"error": ...}`` event,
    which OpenAI SDKs raise as an API error.
    """

    def __init__(self, send: Any, keepalive: float, log: Any = None) -> None:
        self.send = send
        self.log = log or (lambda line: None)
        self.keepalive = keepalive
        self.started = False

    async def wait(self, coro: Awaitable[T]) -> T:
        task = asyncio.ensure_future(coro)
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=self.keepalive or None)
                if done:
                    return task.result()
                if not self.started:
                    headers = [
                        (b"content-type", b"text/event-stream; charset=utf-8"),
                        (b"cache-control", b"no-cache"),
                    ]
                    await self.send({"type": "http.response.start", "status": 200, "headers": headers})
                    self.started = True
                await self.send({"type": "http.response.body", "body": b": keep-alive\n\n", "more_body": True})
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    async def finish(self, status: int, headers: list[tuple[str, str]], body: bytes, log: str | None = None) -> None:
        if not self.started:
            raw = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers]
            raw.append((b"content-length", str(len(body)).encode()))
            await self.send({"type": "http.response.start", "status": status, "headers": raw})
        if log:
            self.log(log)
        await self.send({"type": "http.response.body", "body": body})

    async def finish_error(
        self, status: int, body: bytes, headers: list[tuple[str, str]], log: str | None = None
    ) -> None:
        if not self.started:
            await self.finish(status, headers, body, log=log)
            return
        if log:
            self.log(log)
        try:
            payload = json.loads(body)
        except (ValueError, RecursionError):
            payload = None
        if not (isinstance(payload, dict) and "error" in payload):
            text = body.decode("utf-8", "replace")[:2000]
            payload = {"error": {"message": f"upstream returned HTTP {status}: {text}", "code": status}}
        await self.send({"type": "http.response.body", "body": encode_events([payload])})
