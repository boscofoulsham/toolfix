"""CPU work for one upstream reply, kept off the proxy's event loop.

Decoding, repairing and re-encoding a reply is pure CPU work. A thread is
not enough for large replies: C calls such as ``json.loads`` of a 30 MB body
hold the GIL for their whole run, and the event loop then waits for the GIL
every time it wakes up. So replies above ``ProxyConfig.offload_bytes`` are
handled in a small process pool, and the event loop only moves bytes. Small
replies run in a thread, where a round trip to another process would cost
more than the work itself. If a process pool cannot be started (or a worker
dies), the work runs in a thread instead.

Everything here is a plain function of picklable data, so the same code runs
in a thread, in a worker process, or directly in tests.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from typing import Any

from .repair import Options, Outcome, repair_response
from .sse import assemble_stream, completion_to_chunks, encode_events

__all__ = ["Offload", "ReplyJob", "ReplyResult", "dump_json", "process_reply", "sum_usage"]


def dump_json(obj: Any) -> bytes:
    """Serialise JSON as UTF-8; lone surrogates (valid in JSON escapes, not in
    UTF-8) fall back to ASCII escapes instead of failing."""
    try:
        return json.dumps(obj, ensure_ascii=False).encode()
    except UnicodeEncodeError:
        return json.dumps(obj).encode()


def sum_usage(usages: list[Any]) -> dict[str, Any] | None:
    total: dict[str, Any] = {}
    for u in usages:
        if not isinstance(u, dict):
            continue
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if isinstance(u.get(key), int):
                total[key] = total.get(key, 0) + u[key]
    return total or None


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


def process_reply(job: ReplyJob) -> ReplyResult:
    """Decode, repair and encode one upstream reply."""
    try:
        data = assemble_stream(job.content) if job.sse else json.loads(job.content)
    except (ValueError, RecursionError):
        return ReplyResult(parsed=False)
    usage = data.get("usage") if isinstance(data, dict) else None
    outcome = repair_response(job.request, data, job.options)
    log_lines = _content_log(data, outcome) if job.log_content else []
    result = outcome.response
    if outcome.empty and job.retry_if_empty:
        outcome.response = None
        return ReplyResult(parsed=True, outcome=outcome, usage=usage, retry=True, log_lines=log_lines)
    usages = [*job.usages, usage]
    total = sum_usage(usages) if len(usages) > 1 else None
    if total and isinstance(result, dict):
        # Report the compute of every attempt, not only the last one.
        result = dict(result, usage=total)
    body: bytes | None
    if job.wants_stream:
        if isinstance(result, dict) and isinstance(result.get("choices"), list):
            body = encode_events(completion_to_chunks(result, job.include_usage))
        else:
            # Not a completion (for example {"error": ...} with status 200):
            # send it as one event so the client's SDK can raise it.
            body = encode_events([result])
    elif result is outcome.response and not outcome.changed and job.attempt == 1:
        body = None  # nothing to repair: the upstream body, byte for byte
    else:
        body = dump_json(result)
    outcome.response = None  # not needed by the caller; do not ship it back
    return ReplyResult(parsed=True, outcome=outcome, usage=usage, body=body, log_lines=log_lines)


def _warm() -> int:
    return os.getpid()


class Offload:
    """Runs :func:`process_reply` in a thread or, for large replies, a process pool."""

    def __init__(self, threshold: int, workers: int = 2) -> None:
        #: replies of at least this many bytes go to the process pool
        #: (``0``: all of them; negative: never)
        self.threshold = threshold
        self.workers = max(1, workers)
        self._pool: ProcessPoolExecutor | None = None
        self._unavailable = False

    def _get_pool(self) -> ProcessPoolExecutor | None:
        if self._unavailable:
            return None
        if self._pool is None:
            try:
                # "spawn": a fresh interpreter, never a fork of a process
                # that runs an event loop and threads.
                self._pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"))
            except (OSError, ImportError, NotImplementedError, ValueError):
                self._unavailable = True
                return None
        return self._pool

    def _use_process(self, size: int) -> bool:
        return self.threshold >= 0 and size >= self.threshold

    async def run(self, job: ReplyJob) -> ReplyResult:
        if self._use_process(len(job.content)):
            pool = self._get_pool()
            if pool is not None:
                loop = asyncio.get_running_loop()
                try:
                    result = await loop.run_in_executor(pool, process_reply, job)
                except (BrokenProcessPool, OSError, RuntimeError):
                    # A worker died or the pool could not start one: start
                    # afresh next time, and do this reply in a thread.
                    self._discard_pool()
                else:
                    return result
        return await asyncio.to_thread(process_reply, job)

    def _discard_pool(self) -> None:
        pool, self._pool = self._pool, None
        if pool is not None:
            with contextlib.suppress(Exception):
                pool.shutdown(wait=False, cancel_futures=True)

    def warm(self) -> None:
        """Start the worker processes now (they take a moment to import)."""
        if self.threshold < 0:
            return
        pool = self._get_pool()
        if pool is not None:
            for _ in range(self.workers):
                with contextlib.suppress(Exception):
                    pool.submit(_warm)

    async def aclose(self) -> None:
        """Stop the worker processes and wait for them (cleanly releases the
        pool's semaphores; a reply still being repaired is finished first)."""
        pool, self._pool = self._pool, None
        if pool is not None:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(pool.shutdown, wait=True, cancel_futures=True)
