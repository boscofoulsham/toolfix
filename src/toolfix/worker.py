"""CPU work for one request or reply, kept off the proxy's event loop.

Decoding a request, and decoding, repairing and re-encoding a reply, is pure
CPU work. A thread is not enough for large bodies: C calls such as
``json.loads`` of a 30 MB body hold the GIL for their whole run, and the
event loop then waits for the GIL every time it wakes up. So bodies of at
least ``ProxyConfig.offload_bytes`` are handled in a small pool of worker
processes, and the event loop only moves bytes. Small ones run in a thread,
where a round trip to another process would cost more than the work itself.

The pool is a few lines of ``multiprocessing`` rather than a
``ProcessPoolExecutor``, because it must be able to stop one job:

* when the client goes away, the worker doing its repair is killed and
  replaced, so it does not hold up other requests (review 5 L5);
* a worker that handled a body of ``recycle_bytes`` or more exits afterwards
  and a fresh one takes its place, which gives the memory that body needed
  back to the system (review 5 L4);
* if workers cannot be started, that is logged once, the work runs in a
  thread, and no new worker is tried for a cool-down period (review 5 L6).

Everything here is a plain function of picklable data, so the same code runs
in a thread, in a worker process, or directly in tests.
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import dataclasses
import gc
import json
import multiprocessing
import os
import signal
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from json.decoder import scanstring
from typing import Any

from .jsontext import decode_deep, dumps, load_json
from .repair import Options, Outcome, is_tool_request, repair_response
from .sse import assemble_stream, completion_to_chunks, encode_events

__all__ = [
    "Offload",
    "PreparedRequest",
    "ReplyJob",
    "ReplyResult",
    "WorkerError",
    "dump_json",
    "limit_heap_growth",
    "prepare_request",
    "process_reply",
    "release_memory",
    "sum_usage",
]


def dump_json(obj: Any) -> bytes:
    """Serialise JSON as UTF-8, numbers as they were written (see jsontext);
    lone surrogates (valid in JSON escapes, not in UTF-8) fall back to ASCII
    escapes instead of failing."""
    try:
        return dumps(obj).encode()
    except UnicodeEncodeError:
        return dumps(obj, ensure_ascii=True).encode()


def sum_usage(usages: list[Any]) -> dict[str, Any] | None:
    total: dict[str, Any] = {}
    for u in usages:
        if not isinstance(u, dict):
            continue
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if isinstance(u.get(key), int):
                total[key] = total.get(key, 0) + u[key]
    return total or None


# -- memory ---------------------------------------------------------------------

#: glibc's mallopt() parameter number for M_MMAP_THRESHOLD (malloc.h)
_M_MMAP_THRESHOLD = -3


def limit_heap_growth() -> None:
    """Make glibc serve blocks of 1 MiB or more with ``mmap``, so that freeing
    them gives the memory back to the system at once.

    By default glibc raises this threshold after the first large block is
    freed, and from then on keeps large blocks on its heap: after one 30 MB
    reply the process held ~250 MB it no longer used. Only ``toolfix serve``
    calls this (it changes the whole process). A no-op without glibc.
    """
    with contextlib.suppress(Exception):
        ctypes.CDLL(None).mallopt(_M_MMAP_THRESHOLD, 1 << 20)


def release_memory() -> None:
    """Collect garbage and hand freed heap memory back to the system
    (glibc's ``malloc_trim``; elsewhere only the collection)."""
    gc.collect()
    with contextlib.suppress(Exception):
        ctypes.CDLL(None).malloc_trim(0)


# -- requests -------------------------------------------------------------------

#: Request keys the proxy and the repair read. Only these come back from a
#: worker process: ``messages``, which is most of a large body, stays there.
REQUEST_KEYS = (
    "model",
    "stream",
    "stream_options",
    "tools",
    "functions",
    "tool_choice",
    "function_call",
    "response_format",
)


@dataclass
class PreparedRequest:
    #: the decoded request, cut down to ``REQUEST_KEYS`` (``None``: not a JSON object)
    request: dict[str, Any] | None
    #: it defines tools (and does not forbid calling them): its reply is inspected
    tool: bool = False
    wants_stream: bool = False
    include_usage: bool = False
    #: the body to send upstream; ``None``: the client's bytes, unchanged
    payload: bytes | None = None
    worker_pid: int = field(default_factory=os.getpid)


_WS = " \t\n\r"
_DECODER = json.JSONDecoder()


def _skip(text: str, i: int) -> int:
    n = len(text)
    while i < n and text[i] in _WS:
        i += 1
    return i


def _value_at(text: str, i: int) -> tuple[Any, int]:
    try:
        return _DECODER.raw_decode(text, i)
    except RecursionError:
        return decode_deep(text, i, constants=True)


#: one top-level member: (key, key start, value start, value end, value)
_Member = tuple[str, int, int, int, Any]


def _members(text: str) -> list[_Member]:
    """The members of the JSON object ``text``, with their exact positions.

    Accepts what ``json.loads`` accepts for an object; raises ``ValueError``
    otherwise. Every value is decoded once (C speed), as ``json.loads`` would.
    """
    n = len(text)
    i = _skip(text, 0)
    if i >= n or text[i] != "{":
        raise ValueError("not a JSON object")
    i = _skip(text, i + 1)
    members: list[_Member] = []
    if i < n and text[i] == "}":
        close = i
    else:
        while True:
            if i >= n or text[i] != '"':
                raise ValueError(f"expected a key at {i}")
            ks = i
            key, i = scanstring(text, i + 1, True)
            i = _skip(text, i)
            if i >= n or text[i] != ":":
                raise ValueError(f"expected ':' at {i}")
            vs = _skip(text, i + 1)
            value, ve = _value_at(text, vs)
            members.append((key, ks, vs, ve, value))
            i = _skip(text, ve)
            if i < n and text[i] == ",":
                i = _skip(text, i + 1)
                continue
            if i < n and text[i] == "}":
                close = i
                break
            raise ValueError(f"expected ',' or '}}' at {i}")
    if _skip(text, close + 1) != n:
        raise ValueError("extra data after the object")
    return members


def _not_streamed(text: str, members: list[_Member]) -> str:
    """``text`` with ``"stream"`` set to ``false`` and ``"stream_options"`` removed.

    Every other byte, including the separators between the members that
    stay, is kept as the client sent it.
    """
    out = [text[: members[0][1]]]  # "{" and the whitespace before the first key
    first = True
    for idx, (key, ks, vs, ve, _) in enumerate(members):
        if key == "stream_options":
            continue  # vLLM rejects stream_options on non-streaming requests
        if not first:
            out.append(text[members[idx - 1][3] : ks])  # the separator that preceded it
        first = False
        out.append(text[ks:vs] + "false" if key == "stream" else text[ks:ve])
    out.append(text[members[-1][3] :])  # whitespace, "}" and trailing whitespace
    return "".join(out)


def prepare_request(body: bytes) -> PreparedRequest:
    """Decode a chat completion request and work out what to send upstream.

    The upstream gets the client's own bytes, except that a streaming tool
    request is sent with ``"stream": false`` and without ``stream_options``
    (toolfix needs the whole reply); only those two members are rewritten.
    Never raises: a body it cannot read is not a tool request, and is
    forwarded untouched.
    """
    try:
        text: str | None = body.decode("utf-8") if json.detect_encoding(body) == "utf-8" else None
    except (UnicodeDecodeError, ValueError):
        text = None
    members: list[_Member] | None = None
    request: Any = None
    try:
        if text is not None:
            members = _members(text)
            request = {key: value for key, _, _, _, value in members if key in REQUEST_KEYS}
        else:
            # UTF-16/32 or a BOM: decode it the way json.loads does
            full = load_json(body)
            request = {k: v for k, v in full.items() if k in REQUEST_KEYS} if isinstance(full, dict) else None
    except Exception:  # not JSON, too deep, out of memory: forward it untouched
        return PreparedRequest(None)
    if not isinstance(request, dict) or not is_tool_request(request):
        return PreparedRequest(request if isinstance(request, dict) else None)
    wants_stream = bool(request.get("stream"))
    options = request.get("stream_options")
    include_usage = bool(isinstance(options, dict) and options.get("include_usage")) if wants_stream else False
    payload: bytes | None = None
    if wants_stream:
        try:
            if members is not None and text is not None:
                payload = _not_streamed(text, members).encode("utf-8")
            else:
                full = load_json(body)
                full["stream"] = False
                full.pop("stream_options", None)
                payload = dump_json(full)
        except Exception:
            return PreparedRequest(None)
    return PreparedRequest(request, True, wants_stream, include_usage, payload)


# -- replies --------------------------------------------------------------------


@dataclass
class ReplyJob:
    request: dict[str, Any]
    #: the upstream body, exactly as received
    content: bytes
    #: the upstream reply was server-sent events (it streamed anyway)
    sse: bool
    options: Options
    wants_stream: bool = False
    include_usage: bool = False
    #: 1 for the first attempt; later attempts are retries
    attempt: int = 1
    #: ``usage`` of the earlier attempts, summed into the final reply
    usages: list[Any] = field(default_factory=list)
    #: an empty reply will be retried, so do not encode it
    retry_if_empty: bool = False
    log_content: bool = False


@dataclass
class ReplyResult:
    #: False: the upstream body is not JSON (pass it through as it is)
    parsed: bool
    #: the repair outcome, without its (possibly large) ``response``
    outcome: Outcome | None = None
    #: this attempt's ``usage``
    usage: Any = None
    #: the body to send; ``None`` means "send the upstream bytes unchanged"
    #: (or, with ``retry``, nothing: the request is sent again)
    body: bytes | None = None
    retry: bool = False
    #: ``--log-content`` lines
    log_lines: list[str] = field(default_factory=list)
    #: the process that did the work (differs from the proxy's for offloaded replies)
    worker_pid: int = field(default_factory=os.getpid)


def _contents(resp: Any) -> list[Any]:
    if not isinstance(resp, dict):
        return []
    return [(c.get("message") or {}).get("content") for c in resp.get("choices") or [] if isinstance(c, dict)]


def _content_log(original: Any, outcome: Outcome) -> list[str]:
    lines = [f"content before: {json.dumps(_contents(original), ensure_ascii=False)}"]
    if outcome.changed:
        after = outcome.response
        calls = [(c.get("message") or {}).get("tool_calls") for c in after.get("choices") or [] if isinstance(c, dict)]
        lines.append(f"content after: {json.dumps(_contents(after), ensure_ascii=False)}")
        lines.append(f"tool_calls after: {json.dumps(calls, ensure_ascii=False)}")
    lines.extend(f"note: {note}" for note in outcome.notes)
    return lines


def raw_event(content: bytes) -> bytes:
    """An SSE stream holding ``content`` (a JSON body) as one event, unchanged.

    JSON can only have line breaks between tokens, and SSE joins ``data:``
    lines with ``\\n``, so the client reads back the same JSON value.
    """
    lines = content.splitlines() or [b""]
    return b"".join(b"data: " + line + b"\n" for line in lines) + b"\ndata: [DONE]\n\n"


def _as_stream(data: Any, include_usage: bool) -> bytes:
    if isinstance(data, dict) and isinstance(data.get("choices"), list):
        return encode_events(completion_to_chunks(data, include_usage))
    # Not a completion (for example {"error": ...} with status 200): send it
    # as one event so the client's SDK can raise it.
    return encode_events([data])


def _unprocessed(job: ReplyJob, data: Any, exc: BaseException) -> ReplyResult:
    """The upstream reply, unchanged and marked ``unparsed``, after an error.

    A non-streaming client gets the upstream bytes. A streaming client gets
    the upstream stream if there was one, else the decoded reply as chunks,
    else (it could not even be decoded) the body as one event.
    """
    name = type(exc).__name__
    outcome = Outcome(
        response=None,  # type: ignore[arg-type]
        status="unparsed",
        notes=[f"toolfix could not process this reply ({name}); left as the server sent it"],
        error=f"{name}: {exc}"[:500],
    )
    body: bytes | None = None
    if job.wants_stream:
        body = job.content if job.sse else None
        if body is None and data is not None:
            with contextlib.suppress(Exception):
                body = _as_stream(data, job.include_usage)
        if body is None:
            body = raw_event(job.content)
    usage = data.get("usage") if isinstance(data, dict) else None
    return ReplyResult(parsed=True, outcome=outcome, usage=usage, body=body)


def process_reply(job: ReplyJob) -> ReplyResult:
    """Decode, repair and encode one upstream reply. Never raises: on any
    error (``MemoryError`` included) the reply is passed on unchanged."""
    data: Any = None
    try:
        data = assemble_stream(job.content) if job.sse else load_json(job.content)
    except ValueError:
        return ReplyResult(parsed=False)
    except Exception as exc:
        return _unprocessed(job, None, exc)
    try:
        return _process(job, data)
    except Exception as exc:
        return _unprocessed(job, data, exc)


def _process(job: ReplyJob, data: Any) -> ReplyResult:
    usage = data.get("usage") if isinstance(data, dict) else None
    outcome = repair_response(job.request, data, job.options)
    log_lines = _content_log(data, outcome) if job.log_content else []
    result = outcome.response
    if outcome.empty and job.retry_if_empty:
        outcome.response = None  # type: ignore[assignment]
        return ReplyResult(parsed=True, outcome=outcome, usage=usage, retry=True, log_lines=log_lines)
    usages = [*job.usages, usage]
    total = sum_usage(usages) if len(usages) > 1 else None
    if total and isinstance(result, dict):
        # Report the compute of every attempt, not only the last one.
        result = dict(result, usage=total)
    body: bytes | None
    if job.wants_stream:
        body = _as_stream(result, job.include_usage)
    elif result is outcome.response and not outcome.changed and job.attempt == 1:
        body = None  # nothing to repair: the upstream body, byte for byte
    else:
        body = dump_json(result)
    outcome.response = None  # type: ignore[assignment]  # not needed by the caller; do not ship it back
    return ReplyResult(parsed=True, outcome=outcome, usage=usage, body=body, log_lines=log_lines)


# -- the worker pool --------------------------------------------------------------


class WorkerError(RuntimeError):
    """The job raised inside a worker process (it is not retried in a thread)."""


class _WorkerDied(Exception):
    """The worker process went away during a job."""


class _StartFailed(Exception):
    """A worker process could not be started."""


# Large bodies travel between the proxy and a worker as raw bytes
# (Connection.send_bytes / recv_bytes), never inside a pickle: pickling or
# unpickling a 40 MB bytes object is one long copy that holds the GIL, which
# stalls the proxy's event loop just like decoding it there would.

#: result attributes that may hold a large body
_BLOB_FIELDS = ("body", "payload")


def _split_arg(arg: Any) -> tuple[str, Any, bytes | None]:
    """``(kind, meta, blob)``: ``arg`` with its large bytes taken out."""
    if isinstance(arg, bytes):
        return "bytes", None, arg
    if isinstance(arg, ReplyJob):
        return "job", dataclasses.replace(arg, content=b""), arg.content
    return "plain", arg, None


def _join_arg(kind: str, meta: Any, blob: bytes | None) -> Any:
    if kind == "bytes":
        return blob
    if kind == "job":
        return dataclasses.replace(meta, content=blob)
    return meta


def _send_result(conn: Any, status: str, value: Any) -> None:
    blob_field = None
    blob = None
    if status == "ok" and dataclasses.is_dataclass(value):
        for name in _BLOB_FIELDS:
            data = getattr(value, name, None)
            if isinstance(data, bytes) and len(data) > 65536:
                blob_field, blob = name, data
                value = dataclasses.replace(value, **{name: None})
                break
    conn.send((status, value, blob_field))
    if blob is not None:
        conn.send_bytes(blob)


def _serve(conn: Any) -> None:
    """A worker process: run jobs until told to stop."""
    # Ctrl-C in a terminal reaches the whole process group; the proxy itself
    # stops its workers, so they never print a KeyboardInterrupt.
    with contextlib.suppress(ValueError, OSError):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    limit_heap_growth()
    try:
        conn.send(("ready", os.getpid()))
        while True:
            msg = conn.recv()
            if msg is None:
                return
            func, kind, meta = msg
            blob = conn.recv_bytes() if kind != "plain" else None
            try:
                status, value = "ok", func(_join_arg(kind, meta, blob))
            except BaseException as exc:
                status, value = "error", f"{type(exc).__name__}: {exc}"[:500]
            del meta, blob
            try:
                _send_result(conn, status, value)
            except Exception as exc:  # the result could not be pickled (MemoryError...)
                conn.send(("error", f"{type(exc).__name__}: {exc}"[:500], None))
    except (EOFError, OSError):
        return


class _Worker:
    def __init__(self, ctx: Any, timeout: float) -> None:
        """Start a worker process and wait until it is ready (blocking)."""
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_serve, args=(child,), name="toolfix-worker", daemon=True)
        try:
            self.proc.start()
        except Exception as exc:
            self.conn.close()
            raise _StartFailed(f"{type(exc).__name__}: {exc}") from None
        finally:
            child.close()
        try:
            ready = self.conn.poll(timeout) and self.conn.recv()
        except (EOFError, OSError):
            ready = None
        if not ready:
            self.stop(kill=True)
            code = self.proc.exitcode
            raise _StartFailed(f"worker exited with code {code}" if code is not None else "worker did not start")
        self.pid: int = self.proc.pid  # type: ignore[assignment]

    def call(self, func: Callable[[Any], Any], arg: Any) -> tuple[str, Any]:
        """Run one job (blocking)."""
        kind, meta, blob = _split_arg(arg)
        try:
            self.conn.send((func, kind, meta))
            if blob is not None:
                self.conn.send_bytes(blob)
            status, value, blob_field = self.conn.recv()
            if blob_field is not None:
                value = dataclasses.replace(value, **{blob_field: self.conn.recv_bytes()})
            return status, value
        except (EOFError, OSError) as exc:
            raise _WorkerDied(str(exc)) from None

    def kill(self) -> None:
        """Stop the process now (any job in it is abandoned)."""
        with contextlib.suppress(Exception):
            self.proc.kill()

    def stop(self, kill: bool = False, timeout: float = 5.0) -> None:
        """Ask the process to exit (or kill it) and wait for it (blocking)."""
        if kill:
            self.kill()
        else:
            with contextlib.suppress(Exception):
                self.conn.send(None)
        with contextlib.suppress(Exception):
            self.proc.join(timeout)
        if self.proc.is_alive():
            self.kill()
            with contextlib.suppress(Exception):
                self.proc.join(timeout)
        with contextlib.suppress(Exception):
            self.conn.close()


class Offload:
    """Runs jobs in a thread or, for large bodies, in a worker process."""

    def __init__(
        self,
        threshold: int,
        workers: int = 2,
        *,
        recycle_bytes: int = 4 * 1024 * 1024,
        cooldown: float = 60.0,
        start_timeout: float = 30.0,
        log: Callable[[str], None] | None = None,
    ) -> None:
        #: bodies of at least this many bytes go to a worker process
        #: (``0``: all of them; negative: never)
        self.threshold = threshold
        self.workers = max(1, workers)
        #: a worker that handled a body of at least this size is replaced afterwards
        self.recycle_bytes = recycle_bytes
        #: after a failed start, no worker is started for this many seconds
        self.cooldown = cooldown
        self.start_timeout = start_timeout
        self.log = log or (lambda line: None)
        self._ctx = multiprocessing.get_context("spawn")
        # Threads that wait on worker pipes, starts and stops; kept apart from
        # asyncio's default executor, which runs the small jobs.
        self._io = ThreadPoolExecutor(self.workers * 2 + 2, thread_name_prefix="toolfix-worker-io")
        self._idle: list[_Worker] = []
        self._busy: set[_Worker] = set()
        #: every worker started and not yet retired
        self._live: set[_Worker] = set()
        #: workers being started
        self._starting = 0
        self._waiters: list[asyncio.Future[None]] = []
        self._tasks: set[asyncio.Future[Any]] = set()
        self._down_until = 0.0
        self._warned = False
        self._closed = False
        #: jobs whose worker was killed because the caller went away
        self.cancelled = 0
        #: workers replaced after a large job
        self.recycled = 0
        #: failed worker starts
        self.start_failures = 0
        #: workers that died during a job
        self.deaths = 0

    @property
    def busy(self) -> int:
        return len(self._busy)

    @property
    def pids(self) -> list[int]:
        """Process ids of the live workers."""
        return sorted(w.pid for w in self._live)

    @property
    def _count(self) -> int:
        return len(self._live) + self._starting

    def _use_process(self, size: int) -> bool:
        return self.threshold >= 0 and size >= self.threshold

    def _down(self) -> bool:
        return time.monotonic() < self._down_until

    async def _in_io(self, func: Callable[..., Any], *args: Any) -> Any:
        return await asyncio.get_running_loop().run_in_executor(self._io, func, *args)

    def _background(self, aw: Any) -> None:
        task = asyncio.ensure_future(aw)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _wake(self) -> None:
        while self._waiters:
            fut = self._waiters.pop(0)
            if not fut.done():
                fut.set_result(None)
                return

    def _wake_all(self) -> None:
        while self._waiters:
            fut = self._waiters.pop(0)
            if not fut.done():
                fut.set_result(None)

    # -- starting and stopping workers ------------------------------------------
    def _fill(self) -> None:
        """Start workers (in the background) up to ``workers``."""
        while not self._closed and self._count < self.workers and not self._down():
            self._starting += 1
            self._background(self._spawn())

    async def _spawn(self) -> None:
        try:
            worker = await self._in_io(_Worker, self._ctx, self.start_timeout)
        except Exception as exc:
            self._starting -= 1
            self._start_failed(exc)
            self._wake_all()  # waiters fall back to a thread
            return
        self._starting -= 1
        if self._warned:
            self._warned = False
            self.log("worker processes started")
        if self._closed:
            await self._in_io(worker.stop)
            return
        self._live.add(worker)
        self._idle.append(worker)
        self._wake()

    def _start_failed(self, exc: BaseException) -> None:
        self.start_failures += 1
        self._down_until = time.monotonic() + self.cooldown
        if not self._warned:
            self._warned = True
            self.log(
                f"worker processes could not be started ({exc}); large bodies are handled in a thread, "
                f"which can delay other requests; not trying again for {self.cooldown:g} s"
            )

    def _retire(self, worker: _Worker, kill: bool) -> None:
        """Take ``worker`` out of the pool and stop it in the background."""
        if worker not in self._live:
            return  # already retired (by aclose, for example)
        self._live.discard(worker)
        self._busy.discard(worker)
        if worker in self._idle:
            self._idle.remove(worker)
        if kill:
            worker.kill()  # at once: the thread waiting on its result returns
        self._background(self._in_io(worker.stop, kill))
        self._wake()

    async def _acquire(self) -> _Worker | None:
        """An idle worker, or ``None`` when worker processes are not available."""
        while True:
            while self._idle:
                worker = self._idle.pop()
                if worker.proc.is_alive():
                    self._busy.add(worker)
                    return worker
                self._retire(worker, kill=True)
            if self._closed or (self._down() and self._count == 0):
                return None
            self._fill()
            fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self._waiters.append(fut)
            try:
                await fut
            finally:
                if fut in self._waiters:
                    self._waiters.remove(fut)

    # -- running jobs -------------------------------------------------------------
    async def call(self, func: Callable[[Any], Any], arg: Any, size: int) -> Any:
        """``func(arg)`` in a worker process when ``size`` is large, else in a thread.

        If the caller is cancelled (the client went away) while a worker runs
        the job, that worker is killed and replaced. If the worker dies, the
        job runs again in a thread. If ``func`` raises in the worker,
        :class:`WorkerError` is raised.
        """
        if not self._use_process(size):
            return await asyncio.to_thread(func, arg)
        worker = await self._acquire()
        if worker is None:
            return await asyncio.to_thread(func, arg)
        try:
            status, value = await self._in_io(worker.call, func, arg)
        except asyncio.CancelledError:
            self.cancelled += 1
            self._retire(worker, kill=True)
            self._fill()
            raise
        except _WorkerDied:
            self._retire(worker, kill=True)
            if self._closed:
                raise WorkerError("toolfix is shutting down") from None
            self.deaths += 1
            self.log(f"worker process {worker.pid} stopped during a job; doing that job in a thread")
            return await asyncio.to_thread(func, arg)
        if status != "ok" or size >= self.recycle_bytes:
            # A large job leaves the worker holding the memory it needed, and
            # after an error its state is unknown: replace it.
            self.recycled += 1
            self._retire(worker, kill=False)
            self._fill()
        else:
            self._busy.discard(worker)
            self._idle.append(worker)
            self._wake()
        if status != "ok":
            raise WorkerError(value)
        return value

    async def run(self, job: ReplyJob) -> ReplyResult:
        """:func:`process_reply` for ``job``, offloaded by the size of its body."""
        return await self.call(process_reply, job, len(job.content))  # type: ignore[no-any-return]

    def warm(self) -> None:
        """Start the worker processes now (they take a moment to import).

        Call from the event loop (the proxy does, at start-up).
        """
        if self.threshold >= 0:
            self._fill()

    async def aclose(self) -> None:
        """Stop every worker process and wait for them (a job still running is abandoned)."""
        self._closed = True
        workers = list(self._live)
        busy = set(self._busy)
        self._live.clear()
        self._idle.clear()
        self._busy.clear()
        self._wake_all()
        for w in busy:
            w.kill()
        await asyncio.gather(*(self._in_io(w.stop, w in busy) for w in workers))
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
        self._io.shutdown(wait=False)
