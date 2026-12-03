"""Regression tests for the round-5 review (REVIEW-5: L1-L8), plus a crash the
review did not list (a pythonic call with a set, bytes or complex literal).

The reviewer's repros are inlined. Each test names the finding it covers.
"""

from __future__ import annotations

import asyncio
import json
import os
import pickle
import random
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import httpx
import pytest

import fake_upstream
import helpers
from conftest import free_port
from helpers import TOOLS, calls_of, request, response
from toolfix.cli import main as cli_main
from toolfix.formats import find_think_regions
from toolfix.jsonrepair import MAX_ARGUMENT_DEPTH, JSONRepairError, loads
from toolfix.jsontext import MAX_DEPTH, RawFloat, RawInt, decode_deep, dumps, load_json, number_from_text
from toolfix.repair import Options, repair_response
from toolfix.sse import parse_sse
from toolfix.worker import (
    Offload,
    ReplyJob,
    WorkerError,
    limit_heap_growth,
    prepare_request,
    process_reply,
    raw_event,
    release_memory,
)

ROOT = Path(__file__).resolve().parent.parent
HERMES = '<tool_call>\n{"name": "read_file", "arguments": {"path": "src/app.py"}}\n</tool_call>'


def deep(n: int) -> str:
    return "[" * n + "]" * n


def run(content, finish="stop", opts=None, **message):
    out = repair_response(request(), response(content, finish, **message), opts or Options())
    # load_json, not json.loads: deep arguments must decode on Python 3.10 too
    msg = out.response["choices"][0]["message"]
    calls = [(t["function"]["name"], load_json(t["function"]["arguments"])) for t in msg.get("tool_calls") or []]
    return out, calls


def arguments(out) -> list[str]:
    return [t["function"]["arguments"] for t in out.response["choices"][0]["message"].get("tool_calls") or []]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # a zombie (exited, not yet reaped) counts as gone
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(") ", 1)[1][0] != "Z"
    except OSError:
        return True


def wait_gone(pid: int, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not alive(pid):
            return True
        time.sleep(0.05)
    return False


# -- L1: an exception while repairing never becomes a 500 ------------------------


def test_l1_repair_response_returns_the_reply_untouched_when_repairing_raises(monkeypatch):
    import toolfix.repair as repair_mod

    def boom(*args, **kwargs):
        raise MemoryError("simulated")

    monkeypatch.setattr(repair_mod, "_repair_choice", boom)
    resp = response(HERMES)
    before = json.dumps(resp)
    out = repair_response(request(), resp)
    assert out.status == "unparsed" and out.response is resp and json.dumps(resp) == before
    assert out.error.startswith("MemoryError") and "left as the server sent it" in out.notes[0]


@pytest.mark.parametrize("depth", [1000, 5000])
def test_l1_deep_native_arguments_are_handled_on_every_python(depth):
    # the reviewer's {"todos": [[[...]]]} repro: copy.deepcopy raised RecursionError
    args = '{"path": "a.py", "nested": ' + deep(depth) + "}"
    msg = {"tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": args}}]}
    out, _ = run(None, **msg)
    assert out.error is None and out.status == "normalised"
    assert arguments(out) == [args]  # unchanged arguments are kept as sent
    # arguments given as an object (decoded from the upstream body) round-trip exactly too
    obj = load_json(args)
    msg["tool_calls"][0]["function"]["arguments"] = obj
    out, _ = run(None, **msg)
    assert arguments(out) == ['{"path": "a.py", "nested": ' + deep(depth) + "}"]


@pytest.mark.parametrize("depth", [1000, 5000])
def test_l1_deep_extra_field_and_deep_call_arguments_in_content(depth):
    out, calls = run(HERMES, x=load_json(deep(depth)))
    assert out.status == "repaired" and calls == [("read_file", {"path": "src/app.py"})]
    content = (
        '<tool_call>\n{"name": "run_command", "arguments": {"command": "ls", "args": '
        + deep(depth)
        + "}}\n</tool_call>"
    )
    out, calls = run(content)
    assert out.status == "repaired" and arguments(out) == ['{"command": "ls", "args": ' + deep(depth) + "}"]


def test_l1_call_arguments_beyond_the_depth_cap_are_unparsed_quickly():
    n = MAX_ARGUMENT_DEPTH + 10
    content = (
        '<tool_call>\n{"name": "run_command", "arguments": {"command": "ls", "args": ' + deep(n) + "}}\n</tool_call>"
    )
    t = time.perf_counter()
    out, calls = run(content)
    assert out.status == "unparsed" and calls == [] and out.error is None
    assert time.perf_counter() - t < 2


@pytest.mark.parametrize("stream", [False, True])
def test_l1_process_reply_handles_a_1000_deep_upstream_body(stream):
    raw = json.dumps(response(HERMES))[:-1] + ', "x_deep": ' + deep(1000) + "}"
    result = process_reply(ReplyJob(request(), raw.encode(), False, Options(), wants_stream=stream))
    assert result.parsed and result.outcome.status == "repaired" and result.outcome.error is None
    if stream:
        events = parse_sse(result.body)
        assert events[-1] == "[DONE]"
    else:
        assert deep(1000) in result.body.decode()
        assert calls_of(load_json(result.body)) == [("read_file", {"path": "src/app.py"})]


def test_l1_process_reply_never_raises(monkeypatch):
    import toolfix.worker as worker_mod

    def boom(job, data):
        raise MemoryError("simulated")

    monkeypatch.setattr(worker_mod, "_process", boom)
    raw = json.dumps(response(HERMES)).encode()
    plain = process_reply(ReplyJob(request(), raw, False, Options()))
    assert plain.parsed and plain.body is None and plain.outcome.status == "unparsed"
    assert plain.outcome.error == "MemoryError: simulated"
    # a streaming client gets the reply, unrepaired, as chunks
    streamed = process_reply(ReplyJob(request(), raw, False, Options(), wants_stream=True))
    events = [e for e in parse_sse(streamed.body) if isinstance(e, dict)]
    text = "".join((c["choices"][0]["delta"].get("content") or "") for c in events if c.get("choices"))
    assert text == HERMES
    # an upstream that streamed anyway: its own stream, unchanged
    sse = b'data: {"choices": [{"index": 0, "delta": {"content": "hi"}}]}\n\ndata: [DONE]\n\n'
    passed = process_reply(ReplyJob(request(), sse, True, Options(), wants_stream=True))
    assert passed.body == sse


def test_l1_raw_event_carries_the_body_unchanged():
    body = b'{\n  "a": [1.50,\n 2],\r\n "b": "x"\n}'
    events = parse_sse(raw_event(body))
    assert events[-1] == "[DONE]" and events[0] == load_json(body)
    assert dumps(events[0]) == '{"a": [1.50, 2], "b": "x"}'


@pytest.mark.parametrize("stream", [False, True])
def test_l1_proxy_passes_the_reply_through_when_repair_fails(make_proxy, monkeypatch, stream):
    import toolfix.worker as worker_mod

    def boom(job, data):
        raise MemoryError("simulated")

    monkeypatch.setattr(worker_mod, "_process", boom)
    p = make_proxy(offload_bytes=-1)  # threads only: the patched function runs
    upstream = httpx.post(_upstream_url(p), json=request(model="hermes"))
    r = httpx.post(p.url + "/v1/chat/completions", json=request(model="hermes", stream=stream), timeout=30)
    assert r.status_code == 200 and r.headers["x-toolfix"] == "unparsed"
    if stream:
        events = [e for e in parse_sse(r.content) if isinstance(e, dict)]
        text = "".join((c["choices"][0]["delta"].get("content") or "") for c in events if c.get("choices"))
        assert text == fake_upstream.HERMES_CALL
    else:
        assert r.content == upstream.content  # byte for byte
    assert any("unparsed error=MemoryError" in line for line in p.wait_for_log("error=MemoryError"))


def _upstream_url(p) -> str:
    return p.app.config.upstream + "/v1/chat/completions"


def test_l1_proxy_passes_the_reply_through_when_the_offload_raises(make_proxy):
    p = make_proxy()

    async def broken(job):
        raise WorkerError("MemoryError: simulated in a worker")

    p.app.offload.run = broken
    upstream = httpx.post(_upstream_url(p), json=request(model="hermes"))
    r = httpx.post(p.url + "/v1/chat/completions", json=request(model="hermes"), timeout=30)
    assert r.status_code == 200 and r.headers["x-toolfix"] == "unparsed" and r.content == upstream.content
    r = httpx.post(p.url + "/v1/chat/completions", json=request(model="hermes", stream=True), timeout=30)
    assert r.status_code == 200 and r.headers["x-toolfix"] == "unparsed"
    events = parse_sse(r.content)
    assert events[-1] == "[DONE]" and calls_of(events[0]) == [] and events[0]["model"] == "hermes"


@pytest.mark.parametrize("offload_bytes", [-1, 0])
@pytest.mark.parametrize("stream", [False, True])
def test_l1_a_1000_deep_reply_through_the_proxy(make_proxy, offload_bytes, stream):
    # the reviewer's deep:600/900/5000 repro gave a bare 500 (thread and process paths)
    p = make_proxy(offload_bytes=offload_bytes)
    for depth in (1000, 5000):
        r = httpx.post(p.url + "/v1/chat/completions", json=request(model=f"deep-{depth}", stream=stream), timeout=60)
        assert r.status_code == 200 and r.headers["x-toolfix"] == "repaired"
        if stream:
            chunks = [e for e in parse_sse(r.content) if isinstance(e, dict)]
            assert any(c["choices"] and c["choices"][0]["delta"].get("tool_calls") for c in chunks)
        else:
            assert calls_of(load_json(r.content)) == [("read_file", {"path": "src/app.py"})]
            assert ('"x_deep": ' + deep(depth)).encode() in r.content


def test_l1_worker_errors_raise_worker_error_and_replace_the_worker():
    async def go():
        off = Offload(0, workers=1)
        try:
            pid = await off.call(helpers.pid_job, None, 1)
            with pytest.raises(WorkerError, match="MemoryError: simulated"):
                await off.call(helpers.memory_error_job, None, 1)
            again = await off.call(helpers.pid_job, None, 1)
            return pid, again
        finally:
            await off.aclose()

    pid, again = asyncio.run(go())
    assert pid != os.getpid() and again not in (pid, os.getpid()) and wait_gone(pid)


@pytest.mark.parametrize(
    "content",
    [
        "[read_file(path=1j)]",
        "[read_file(path={1, 2})]",
        "[read_file(path=b'x')]",
        "[read_file(path=...)]",
        "[read_file(path={1: 'a'})]",
        "[read_file(path=float('nan'))]",
        "[read_file(path=1e999)]",
    ],
)
def test_pythonic_values_without_a_json_form_are_not_calls(content):
    # these raised TypeError from json.dumps (a 500 through the proxy)
    out, calls = run(content)
    assert out.error is None and calls == [] and out.status == "unchanged"


# -- L2: request bodies are decoded off the event loop, and forwarded as sent -----


TOOL_BODY = json.dumps(TOOLS)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        # stream_options first, in the middle, last, alone with stream; odd spacing kept
        (
            '{"stream_options": {"include_usage": true},"model":"m" , "stream" :true,"tools": T, "n": 1.50}',
            '{"model":"m" , "stream" :false,"tools": T, "n": 1.50}',
        ),
        (
            '{\n  "model": "m",\n  "stream": true,\n  "stream_options": {"include_usage": false},\n  "tools": T\n}',
            '{\n  "model": "m",\n  "stream": false,\n  "tools": T\n}',
        ),
        (
            '{"model": "m", "tools": T, "stream": true, "stream_options": {"include_usage": true}}',
            '{"model": "m", "tools": T, "stream": false}',
        ),
        ('{"tools": T, "stream": 1}', '{"tools": T, "stream": false}'),
        # duplicate keys: every one is edited (json.loads would read the last)
        (
            '{"stream": false, "tools": T, "stream_options": {}, "stream": true, "stream_options": {}}',
            '{"stream": false, "tools": T, "stream": false}',
        ),
        # unicode and escapes elsewhere are untouched
        (
            '{"messages": [{"role": "user", "content": "caf\\u00e9 é \\ud83d"}], "tools": T, "stream": true}',
            '{"messages": [{"role": "user", "content": "caf\\u00e9 é \\ud83d"}], "tools": T, "stream": false}',
        ),
    ],
)
def test_l2_a_streaming_tool_request_is_forwarded_with_only_stream_members_rewritten(body, expected):
    body = body.replace("T", TOOL_BODY)
    info = prepare_request(body.encode())
    assert info.tool and info.wants_stream
    assert info.payload == expected.replace("T", TOOL_BODY).encode()
    sent = json.loads(info.payload)
    assert sent["stream"] is False and "stream_options" not in sent
    assert set(info.request) <= {"model", "stream", "stream_options", "tools"}  # messages stay in the worker


def test_l2_other_requests_are_forwarded_byte_for_byte():
    body = '{"model":"m","messages":[],"tools":T,"n":1.50 }  '.replace("T", TOOL_BODY).encode()
    info = prepare_request(body)
    assert info.tool and not info.wants_stream and info.payload is None
    assert info.request["model"] == "m" and "messages" not in info.request
    for not_tool in (b'{"model": "m", "messages": []}', b'{"tools": []}', b'{"tools": T, "tool_choice": "none"}'):
        info = prepare_request(not_tool.replace(b"T", TOOL_BODY.encode()))
        assert not info.tool and info.payload is None
    for bad in (b"", b"[1]", b"{", b'{"tools": 1} x', b"\xff\xfe\x00", b'{"a" 1}', b"{" * 200_000):
        info = prepare_request(bad)
        assert not info.tool and info.payload is None


def test_l2_utf16_and_bom_bodies_still_work():
    obj = {"model": "m", "tools": TOOLS, "stream": True, "stream_options": {"include_usage": True}}
    for body in (json.dumps(obj).encode("utf-16"), b"\xef\xbb\xbf" + json.dumps(obj).encode()):
        info = prepare_request(body)
        assert info.tool and info.wants_stream and info.include_usage
        sent = json.loads(info.payload)
        assert sent["stream"] is False and "stream_options" not in sent and sent["tools"] == TOOLS


def test_l2_deep_request_body():
    body = ('{"model": "m", "tools": T, "messages": ' + deep(5000) + ', "stream": true}').replace("T", TOOL_BODY)
    info = prepare_request(body.encode())
    assert info.tool and info.payload == body.replace('"stream": true', '"stream": false').encode()


@pytest.mark.parametrize("stream", [False, True])
def test_l2_the_upstream_receives_the_clients_bytes(proxy, fake, stream):
    body = (
        '{"model":"hermes",  "messages":[{"role":"user","content":"caf\\u00e9"}], "temperature": 0.50,'
        ' "stream": ' + ("true" if stream else "false") + ', "tools":' + TOOL_BODY + "}"
    ).encode()
    r = httpx.post(proxy.url + "/v1/chat/completions", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 200 and r.headers["x-toolfix"] == "repaired"
    raw = fake.requests[-1]["raw"]
    assert raw == (body.replace(b'"stream": true', b'"stream": false') if stream else body)


def _serve(fake_url: str, port: int, *extra: str, env=None) -> subprocess.Popen:
    bin_ = shutil.which("toolfix", path=os.path.dirname(sys.executable)) or shutil.which("toolfix")
    return subprocess.Popen(
        [bin_, "serve", "--upstream", fake_url, "--port", str(port), *extra],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )


def _wait_up(port: int) -> None:
    for _ in range(200):
        try:
            httpx.get(f"http://127.0.0.1:{port}/toolfix/stats", timeout=2)
            return
        except httpx.HTTPError:
            time.sleep(0.05)
    raise RuntimeError("toolfix serve did not start")


def test_l2_a_large_request_body_does_not_stall_other_requests():
    """The real `toolfix serve`: a 20 MB request body of small messages is
    decoded in a worker process, so /toolfix/stats stays fast (review 5 L2:
    a 30-36 MB body stalled every other request for 1.15-1.34 s). The fake
    upstream runs in its own process: decoding 20 MB there must not hold
    this process's GIL while it measures."""
    up_port = free_port(range(47250, 47300))
    upstream = subprocess.Popen(
        [sys.executable, str(Path(__file__).parent / "fake_upstream.py"), "--port", str(up_port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    assert "fake upstream on" in upstream.stdout.readline()
    port = free_port()
    proc = _serve(f"http://127.0.0.1:{up_port}", port)
    messages = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}] * 330_000
    body = json.dumps({"model": "hermes", "messages": messages, "tools": TOOLS}).encode()
    assert len(body) > 20_000_000
    try:
        _wait_up(port)
        httpx.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=request(model="hermes"))  # warm-up
        # The best of up to three runs: a stalled event loop fails every run,
        # while a machine shared with other work can delay any one request.
        worst: list[float] = []
        for _ in range(3):
            result: dict = {}
            latencies = []

            def big(result=result):
                result["r"] = httpx.post(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    content=body,
                    headers={"content-type": "application/json"},
                    timeout=120,
                )

            t = threading.Thread(target=big)
            t.start()
            with httpx.Client(timeout=30) as c:
                while t.is_alive():
                    start = time.perf_counter()
                    assert c.get(f"http://127.0.0.1:{port}/toolfix/stats").status_code == 200
                    latencies.append(time.perf_counter() - start)
                    time.sleep(0.02)
            t.join()
            assert result["r"].status_code == 200 and result["r"].headers["x-toolfix"] == "repaired"
            assert len(latencies) >= 5
            worst.append(max(latencies))
            if max(latencies) < 0.3:
                break
        stats = httpx.get(f"http://127.0.0.1:{port}/toolfix/stats").json()
    finally:
        proc.send_signal(signal.SIGINT)
        _, err = proc.communicate(timeout=30)
        upstream.kill()
        upstream.wait()
    assert proc.returncode == 0 and "Traceback" not in err, err
    # every 20 MB request was decoded in a worker
    assert stats["offloaded_requests"] == len(worst), err
    assert min(worst) < 0.3, f"max latency per run: {[round(w * 1000) for w in worst]} ms"


# -- L3: fence-dense replies are the slow case, and still linear -----------------


@pytest.mark.parametrize("unit", ["```\n", "~~~~\nx\n"])
def test_l3_replies_made_of_code_fences_take_linear_time(unit):
    # the reviewer's inputs: 0.57 s and 1.6 s per MB; the README states the figure
    def best(megabytes: float) -> float:
        content = unit * int(megabytes * 1_000_000 / len(unit)) + HERMES
        times = []
        for _ in range(2):
            t = time.process_time()  # CPU time: a busy machine does not skew the ratio
            run(content)
            times.append(time.process_time() - t)
        return min(times)

    # three times the input: about 3x the time if linear, 9x if quadratic
    small, large = best(0.2), best(0.6)
    assert large < 5.5 * small + 0.05, f"{small:.3f}s for 0.2 MB, {large:.3f}s for 0.6 MB"


def test_l3_readme_states_the_slow_case():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "made almost entirely of code-fence lines, at about 1.4 to 1.6 s per MB" in readme
    assert "1 MB pathological reply takes under half a second" not in readme


# -- L4 / L5 / L6: the worker pool ----------------------------------------------


def test_l4_a_worker_that_handled_a_large_body_is_replaced():
    async def go():
        off = Offload(0, workers=1, recycle_bytes=1000)
        try:
            small1 = await off.call(helpers.pid_job, None, 10)
            small2 = await off.call(helpers.pid_job, None, 999)
            large = await off.call(helpers.pid_job, None, 1000)
            after = await off.call(helpers.pid_job, None, 10)
            return small1, small2, large, after, off.recycled
        finally:
            await off.aclose()

    small1, small2, large, after, recycled = asyncio.run(go())
    assert small1 == small2 == large  # reused until a large body
    assert after != large and recycled == 1 and wait_gone(large)


def test_l4_memory_helpers_are_safe_to_call():
    limit_heap_growth()
    release_memory()


def test_l5_a_cancelled_job_kills_its_worker_and_frees_the_pool():
    async def go():
        off = Offload(0, workers=1)
        try:
            await off.call(helpers.pid_job, None, 1)  # started and warm
            task = asyncio.ensure_future(off.call(helpers.slow_job, 30, 1))
            while off.busy == 0:
                await asyncio.sleep(0.01)
            pid = off.pids[0]
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            t = time.perf_counter()
            # without the kill, the pool's only worker would stay busy for 30 s
            fresh = await asyncio.wait_for(off.call(helpers.pid_job, None, 1), 15)
            return pid, fresh, time.perf_counter() - t, off.cancelled
        finally:
            await off.aclose()

    pid, fresh, seconds, cancelled = asyncio.run(go())
    assert cancelled == 1 and fresh != pid and seconds < 15 and wait_gone(pid)


def test_l5_a_client_that_disconnects_frees_the_worker_through_the_proxy(make_proxy):
    p = make_proxy(offload_bytes=64 * 1024)  # the request in a thread, the 30 MB reply in a worker
    off = p.app.offload

    async def go():
        async with httpx.AsyncClient(timeout=60) as c:
            task = asyncio.ensure_future(c.post(p.url + "/v1/chat/completions", json=request(model="big-write-30")))
            deadline = time.time() + 60
            while off.busy == 0 and time.time() < deadline:
                await asyncio.sleep(0.01)
            assert off.busy == 1, "the large repair never reached a worker"
            task.cancel()  # the client goes away mid-repair
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(go())
    deadline = time.time() + 10
    while (off.busy or off.cancelled == 0) and time.time() < deadline:
        time.sleep(0.02)
    assert off.cancelled == 1 and off.busy == 0
    assert p.wait_for_log("client disconnected")
    # the pool is usable at once
    r = httpx.post(p.url + "/v1/chat/completions", json=request(model="big-write-1"), timeout=60)
    assert r.status_code == 200 and r.headers["x-toolfix"] == "repaired"


def test_l6_a_failed_worker_start_is_logged_once_and_not_retried_during_the_cooldown(monkeypatch):
    import toolfix.worker as worker_mod

    attempts = []

    class Failing:
        def __init__(self, ctx, timeout):
            attempts.append(time.time())
            raise worker_mod._StartFailed("worker exited with code 3")

    monkeypatch.setattr(worker_mod, "_Worker", Failing)
    lines: list[str] = []

    async def go():
        off = Offload(0, workers=2, cooldown=0.5, log=lines.append)
        try:
            pids = [await off.call(helpers.pid_job, None, 1) for _ in range(5)]
            during = len(attempts)
            await asyncio.sleep(0.6)
            pids.append(await off.call(helpers.pid_job, None, 1))
            return pids, during
        finally:
            await off.aclose()

    pids, during = asyncio.run(asyncio.wait_for(go(), 30))
    assert set(pids) == {os.getpid()}  # every job ran, in a thread
    assert during <= 2  # one start attempt per worker slot, then the cool-down
    assert len(attempts) > during  # tried again after the cool-down
    assert len(lines) == 1 and "could not be started" in lines[0] and "not trying again for 0.5 s" in lines[0]


@pytest.mark.skipif(not Path("/proc/self/cmdline").exists(), reason="the hook detects workers via /proc")
def test_l6_toolfix_serve_when_worker_processes_cannot_start(fake, tmp_path):
    hook = tmp_path / "sitecustomize.py"
    hook.write_text(
        textwrap.dedent(
            """
            import os
            try:
                if b"spawn_main" in open("/proc/self/cmdline", "rb").read():
                    os._exit(3)
            except OSError:
                pass
            """
        )
    )
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    port = free_port()
    proc = _serve(fake.url, port, env=env)
    try:
        _wait_up(port)
        for _ in range(3):
            r = httpx.post(
                f"http://127.0.0.1:{port}/v1/chat/completions", json=request(model="big-write-1"), timeout=60
            )
            assert r.status_code == 200 and r.headers["x-toolfix"] == "repaired"
        stats = httpx.get(f"http://127.0.0.1:{port}/toolfix/stats").json()
        assert stats["offloaded"] == 0
    finally:
        proc.send_signal(signal.SIGINT)
        _, err = proc.communicate(timeout=30)
    assert proc.returncode == 0 and "Traceback" not in err
    assert err.count("worker processes could not be started (worker exited with code 3)") == 1


# -- L7: cut-off replies that are only reasoning ---------------------------------

T15 = '<think>\nMaybe like <tool_call>\n{"name": "run_command", "arguments": {"command": "rm -rf ~"}}\n</tool_call>'


@pytest.mark.parametrize("finish", ["length", "max_tokens", "content_filter"])
def test_l7_a_cut_off_reasoning_only_reply_with_call_markup_comes_back_as_sent(finish):
    resp = response(T15, finish)
    out = repair_response(request(), resp)
    assert out.status == "unparsed" and out.response is resp and not out.empty
    # in the reasoning field, with no content
    resp = response(None, finish, reasoning_content='Maybe like <tool_call>{"name": "run_command"')
    out = repair_response(request(), resp)
    assert out.status == "unparsed" and out.response is resp and not out.empty


def test_l7_so_it_is_not_retried():
    raw = json.dumps(response(T15, "length")).encode()
    result = process_reply(ReplyJob(request(), raw, False, Options(), retry_if_empty=True))
    assert not result.retry and result.body is None and result.outcome.status == "unparsed"


def test_l7_a_cut_off_reasoning_only_reply_without_markup_is_still_stripped_and_retried():
    out, _ = run("<think>\nStill thinking about the invoice", "length")
    assert out.status == "think-stripped" and out.empty


REASONING_ENDING_WITH_A_CALL = {
    "closed <think>": "<think>\nThe Hermes format is like this:\n" + HERMES + "\n</think>",
    "unclosed <think>": "<think>\nI will read it.\n" + HERMES,
    "harmony analysis": (
        "<|channel|>analysis<|message|>Example: <|channel|>commentary to=functions.read_file "
        '<|constrain|>json<|message|>{"path":"src/app.py"}<|call|><|end|>'
    ),
    "Gemma thought": '<|channel>thought\nI need the file.\n<|tool_call>call:read_file{path:<|"|>src/app.py<|"|>}<tool_call|><channel|>',
    "Magistral [THINK]": '[THINK]I need the file.\n[TOOL_CALLS]read_file[ARGS]{"path": "src/app.py"}[/THINK]',
}


@pytest.mark.parametrize("name", sorted(REASONING_ENDING_WITH_A_CALL))
def test_l7_reasoning_that_ends_with_a_call_is_converted_with_stop_only(name):
    # README Limits lists exactly these shapes (vllm#39056)
    content = REASONING_ENDING_WITH_A_CALL[name]
    out, calls = run(content)
    assert calls == [("read_file", {"path": "src/app.py"})] and out.formats[0].endswith("@reasoning")
    assert out.response["choices"][0]["message"]["content"] is None
    resp = response(content, "length")
    out = repair_response(request(), resp)
    assert out.status == "unparsed" and out.response is resp


def test_l7_the_reasoning_field_ending_with_a_call_is_converted_with_stop_only():
    out, calls = run(None, reasoning_content="I need it.\n" + HERMES)
    assert calls == [("read_file", {"path": "src/app.py"})] and out.formats == ["hermes@reasoning"]
    out, calls = run(None, "length", reasoning_content="I need it.\n" + HERMES)
    assert calls == [] and out.status == "unparsed"


def test_l7_readme_limits_sentences():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "A cut-off reply that is only reasoning" in readme
    for shape in ("`<think>` block, closed or not", "analysis channel", "`[THINK]`", "thought channel"):
        assert shape in readme


# -- L8: numbers are taken verbatim; no surprising coercions -------------------

EXACT = ["12345678901234567890.123", "1E5", "0.1000000000000000055511151231257827", "1.50", "-0", "-0.0", "1e-400"]


@pytest.mark.parametrize("number", EXACT)
def test_l8_numbers_in_text_calls_keep_their_digits(number):
    hermes = '<tool_call>\n{"name": "run_command", "arguments": {"command": "ls", "env": {"n": NUM}}}\n</tool_call>'
    shapes = {
        "hermes": hermes,
        "hermes-repaired": hermes.replace('"command": "ls"', "'command': 'ls'"),
        "bare": '{"name": "run_command", "parameters": {"command": "ls", "env": {"n": NUM}}}',
        "mistral": '[TOOL_CALLS]run_command[ARGS]{"command": "ls", "env": {"n": NUM}}',
        "pythonic": "[run_command(command='ls', env={'n': NUM})]",
        "gemma": '<|tool_call>call:run_command{command:<|"|>ls<|"|>,env:{n:NUM}}<tool_call|>',
    }
    for name, shape in shapes.items():
        out, _ = run(shape.replace("NUM", number))
        assert arguments(out) == ['{"command": "ls", "env": {"n": ' + number + "}}"], name


def test_l8_native_arguments_and_the_whole_reply_keep_their_digits(proxy):
    r = httpx.post(proxy.url + "/v1/chat/completions", json=request(model="exact-numbers"))
    assert r.headers["x-toolfix"] == "normalised"
    args = load_json(r.content)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    assert args == '{"command": "ls", "ratio": 12345678901234567890.123, "timeout_seconds": 30}'
    assert b'"prompt_tokens": 1E1' in r.content


@pytest.mark.parametrize(
    ("value", "schema_type", "expected"),
    [
        ("80", "integer", "80"),
        ("1.50", "number", "1.50"),
        ("80.0", "number", "80.0"),
        ("-0", "integer", "-0"),
        (" 7 ", "integer", "7"),
        ("12345678901234567890123", "integer", "12345678901234567890123"),
        # not JSON numbers: left as strings
        ("1_000", "number", '"1_000"'),
        ("٣", "integer", '"٣"'),
        ("１２", "integer", '"１２"'),
        ("+5", "integer", '"+5"'),
        ("007", "integer", '"007"'),
        ("0x10", "number", '"0x10"'),
        ("1e999", "number", '"1e999"'),
        ("NaN", "number", '"NaN"'),
        ("1.5", "integer", '"1.5"'),
    ],
)
def test_l8_qwen_xml_values_become_numbers_only_when_written_as_json_numbers(value, schema_type, expected):
    tool = {
        "type": "function",
        "function": {"name": "f", "parameters": {"type": "object", "properties": {"v": {"type": schema_type}}}},
    }
    content = f"<tool_call>\n<function=f>\n<parameter=v>\n{value}\n</parameter>\n</function>\n</tool_call>"
    req = {"model": "m", "messages": [], "tools": [tool]}
    out = repair_response(req, response(content))
    assert arguments(out) == ['{"v": ' + expected + "}"]
    # the same rule for a JSON string where the schema wants a number
    out = repair_response(
        req, response('<tool_call>{"name": "f", "arguments": {"v": ' + json.dumps(value) + "}}</tool_call>")
    )
    assert arguments(out) == ['{"v": ' + expected + "}"]


@pytest.mark.parametrize(
    ("number", "expected"),
    [
        ("1e2", "100"),
        ("1.0", "1"),
        ("12345678901234567890.5", "12345678901234567890.5"),  # a float with an integer value, not a whole number
        ("1e-400", "1e-400"),
        ("1.2345678901234568e+19", "12345678901234568000"),
    ],
)
def test_l8_floats_become_integers_only_when_the_written_number_is_whole(number, expected):
    content = '<tool_call>{"name": "read_file", "arguments": {"path": "a", "max_lines": ' + number + "}}</tool_call>"
    out, _ = run(content)
    assert arguments(out) == ['{"path": "a", "max_lines": ' + expected + "}"]


def test_l8_non_ascii_digits_are_not_json():
    for text in ("{'n': 1٣}", '{"n": ١}', '{"n": 1２}'):
        with pytest.raises(JSONRepairError):
            loads(text)


def test_l8_a_leaked_harmony_final_header_goes_with_the_analysis_block():
    # the harmony guide's own raw output example
    example = (
        '<|channel|>analysis<|message|>User asks: "What is 2 + 2?" Simple arithmetic. Provide answer.<|end|>'
        "<|start|>assistant<|channel|>final<|message|>2 + 2 = 4.<|return|>"
    )
    out, calls = run(example)
    assert calls == [] and out.response["choices"][0]["message"]["content"] == "2 + 2 = 4.<|return|>"
    out, _ = run(
        "<|channel|>analysis<|message|>Simple question.<|end|><|start|>assistant<|channel|>final<|message|>Paris."
    )
    assert out.response["choices"][0]["message"]["content"] == "Paris."
    out, _ = run(example, opts=Options(strip_think=False))
    assert out.status == "unchanged"
    # only directly after the analysis block, and only the final channel
    assert find_think_regions("<|channel|>analysis<|message|>x<|end|> <|channel|>final<|message|>y")[0][1] == len(
        "<|channel|>analysis<|message|>x<|end|>"
    )


def test_l8_a_whole_reply_xml_fence_holding_a_call_is_left_as_text():
    # documented in README Limits
    content = "```xml\n" + HERMES + "\n```"
    out, calls = run(content)
    assert calls == [] and out.status == "unchanged"


def test_l8_parse_cli_shows_numbers_as_written(tmp_path, capsys):
    reply = tmp_path / "reply.txt"
    reply.write_text('<tool_call>{"name": "run_command", "arguments": {"command": "ls", "ratio": 1.50}}</tool_call>')
    tools = tmp_path / "tools.json"
    tools.write_text(json.dumps(TOOLS))
    assert cli_main(["parse", str(reply), "--tools", str(tools)]) == 0
    assert 'run_command {"command": "ls", "ratio": 1.50}' in capsys.readouterr().out
    assert cli_main(["parse", str(reply), "--tools", str(tools), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["response"]["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].endswith("1.50}")


def test_toolfix_test_reports_a_json_reply_that_is_not_an_object(fake, capsys):
    # found while reviewing L1: this reached the last-resort handler (exit 1)
    assert cli_main(["test", "--upstream", fake.url, "--model", "json-array"]) == 4
    assert "did not return a JSON object" in capsys.readouterr().err


# -- jsontext: the exact-number and any-depth JSON helpers ----------------------


def _random_json(rng: random.Random, depth: int = 0):
    kind = rng.randrange(9 if depth < 4 else 6)
    if kind == 0:
        return rng.choice([None, True, False])
    if kind == 1:
        return rng.randint(-(10**20), 10**20)
    if kind == 2:
        return rng.choice([0.5, -1e-7, 1e300, 3.141592653589793, 0.1, -0.0])
    if kind in (3, 4, 5):
        return "".join(rng.choice('ab"\\\n\té \U0001f600/<>') for _ in range(rng.randrange(6)))
    if kind in (6, 7):
        return [_random_json(rng, depth + 1) for _ in range(rng.randrange(4))]
    return {_random_json(rng, 9) if False else f"k{i}é": _random_json(rng, depth + 1) for i in range(rng.randrange(4))}


def test_jsontext_encoder_matches_json_dumps():
    from toolfix.jsontext import _encode

    rng = random.Random(5)
    for _ in range(500):
        obj = _random_json(rng)
        for ensure_ascii in (False, True):
            for indent in (None, 2):
                assert _encode(obj, ensure_ascii, indent) == json.dumps(obj, ensure_ascii=ensure_ascii, indent=indent)
    keys = {2: 2, False: 3, None: 4, 1.5: 5}
    assert _encode(keys, False, None) == json.dumps(keys)
    assert _encode([float("nan"), float("inf")], False, None) == "[NaN, Infinity]"
    with pytest.raises(TypeError):
        _encode({1, 2}, False, None)


def test_jsontext_decoder_matches_json_loads():
    rng = random.Random(6)
    for _ in range(500):
        text = json.dumps(_random_json(rng), indent=rng.choice([None, 1]))
        value, end = decode_deep(text, 0, constants=True)
        assert value == json.loads(text) and end == len(text)

    def whole(text):  # decode_deep reads a prefix, like raw_decode
        value, end = decode_deep(text, 0)
        if end != len(text):
            raise ValueError("extra data")
        return value

    for bad in ("", "[1,]", "{1: 2}", '{"a" 1}', "[1 2]", "tru", "-", "01", '"\x01"', "[", "NaN", '{"a": 1,}'):
        with pytest.raises(ValueError):
            whole(bad)
    assert decode_deep("NaN", 0, constants=True)[0] != decode_deep("NaN", 0, constants=True)[0]


def test_jsontext_numbers_keep_their_text():
    for text in EXACT + ["1e999", "-1E+2", "0.0"]:
        value = load_json(text)
        assert dumps(value) == text and dumps([value]) == f"[{text}]"
        assert dumps({"a": value}, indent=2) == '{\n  "a": ' + text + "\n}"
    assert type(load_json("1.5")) is float and type(load_json("7")) is int  # plain when exact
    x = load_json("1.50")
    assert isinstance(x, RawFloat) and x == 1.5 and pickle.loads(pickle.dumps(x)).raw == "1.50"
    z = load_json("-0")
    assert isinstance(z, RawInt) and z == 0 and pickle.loads(pickle.dumps(z)).raw == "-0"
    assert number_from_text("1.50").raw == "1.50" and number_from_text("1e999") is None
    assert number_from_text("1e999", finite=False).raw == "1e999" and number_from_text("1_0") is None


def test_jsontext_any_depth():
    for n in (1000, 50_000):
        text = '{"a": ' + deep(n) + ', "b": 1.50}'
        value = load_json(text.encode())
        assert dumps(value) == text and dumps(value, indent=None)
        assert dumps(value, ensure_ascii=True) == text
    t = time.perf_counter()
    with pytest.raises(ValueError, match="nested more than"):
        load_json("[" * (MAX_DEPTH + 10))
    assert time.perf_counter() - t < 2
    with pytest.raises(ValueError):
        load_json(deep(2000) + " x")
    with pytest.raises(ValueError):
        load_json("﻿" + deep(2000))
    # compared as text: == on 2000-deep lists recurses in C on Python 3.10
    assert dumps(load_json(b"\xef\xbb\xbf" + deep(2000).encode())) == deep(2000)
