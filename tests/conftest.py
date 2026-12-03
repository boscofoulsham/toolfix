from __future__ import annotations

import io
import socket
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn

sys.path.insert(0, str(Path(__file__).parent))

import fake_upstream
from toolfix.proxy import ProxyConfig, Stats, ToolfixApp

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"

# This repo's tests use ports 47200-47299 only: 47200-47249 for proxies,
# 47250-47299 for fake upstreams.
PROXY_PORTS = range(47200, 47250)


def bind_free(ports: range = PROXY_PORTS) -> socket.socket:
    for port in ports:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        # allow reuse of ports left in TIME_WAIT by earlier tests (Linux still
        # refuses a second listener on the same port)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            s.close()
            continue
        return s
    raise RuntimeError(f"no free port in {ports}")


def free_port(ports: range = PROXY_PORTS) -> int:
    s = bind_free(ports)
    port = s.getsockname()[1]
    s.close()
    return port


class RunningProxy:
    def __init__(self, app: ToolfixApp, server: uvicorn.Server, thread: threading.Thread, port: int, log: io.StringIO):
        self.app = app
        self.server = server
        self.thread = thread
        self.port = port
        self.log = log

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def wait_for_log(self, needle: str, timeout: float = 10.0) -> list[str]:
        """Wait until a log line containing ``needle`` exists; return all lines."""
        deadline = time.time() + timeout
        while True:
            lines = self.log.getvalue().splitlines()
            if any(needle in line for line in lines) or time.time() > deadline:
                return lines
            time.sleep(0.01)

    def log_lines(self, n: int, timeout: float = 5.0) -> list[str]:
        """Wait until at least ``n`` log lines exist (lines are written after the response)."""
        deadline = time.time() + timeout
        while True:
            lines = self.log.getvalue().splitlines()
            if len(lines) >= n or time.time() > deadline:
                return lines
            time.sleep(0.01)

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)


def start_proxy(upstream: str, **kwargs) -> RunningProxy:
    log = io.StringIO()
    config = ProxyConfig(upstream=upstream, log_stream=log, **kwargs)
    app = ToolfixApp(config)
    sock = bind_free()
    port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            app, log_level="warning", access_log=False, lifespan="on", server_header=False, date_header=False
        )
    )
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("proxy did not start")
        time.sleep(0.02)
    return RunningProxy(app, server, thread, port, log)


@pytest.fixture(scope="session")
def upstream():
    server = fake_upstream.start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def fake(upstream):
    upstream.reset()
    return upstream


@pytest.fixture(scope="session")
def shared_proxy(upstream):
    running = start_proxy(upstream.url)
    yield running
    running.stop()


@pytest.fixture
def proxy(fake, shared_proxy):
    """The default proxy, with fresh counters and log for each test."""
    # Requests from the previous test (a disconnect, for example) may still be
    # finishing; wait until they have written their log lines.
    deadline = time.time() + 10
    while shared_proxy.app.in_flight and time.time() < deadline:
        time.sleep(0.01)
    shared_proxy.app.stats = Stats()
    shared_proxy.log.seek(0)
    shared_proxy.log.truncate()
    return shared_proxy


@pytest.fixture
def make_proxy(fake):
    started: list[RunningProxy] = []

    def factory(upstream_url: str | None = None, **kwargs) -> RunningProxy:
        p = start_proxy(upstream_url or fake.url, **kwargs)
        started.append(p)
        return p

    yield factory
    for p in started:
        p.stop()
