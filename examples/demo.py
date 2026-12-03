"""End-to-end demo with invented data: client -> toolfix -> fake model server.

Starts the fake model server from tests/fake_upstream.py (it answers in
Qwen3-Coder XML, the way a misconfigured local server hands it back), starts
`toolfix serve` in front of it, sends one tool-calling request with only the
standard library, prints what the client receives, then shows toolfix's log.

Run from a clone of the repo, with toolfix installed:

    python examples/demo.py
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import fake_upstream  # noqa: E402


def free_port(ports: range = range(47200, 47250)) -> int:
    for port in ports:
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise SystemExit("no free port for the demo proxy")


def main() -> int:
    upstream = fake_upstream.start(range(47250, 47300))
    proxy_port = free_port()
    tools = json.loads((ROOT / "examples" / "tools.json").read_text())
    proxy = subprocess.Popen(
        [sys.executable, "-m", "toolfix", "serve", "--upstream", upstream.url, "--port", str(proxy_port)],
        stderr=subprocess.PIPE,
        text=True,
    )
    base = f"http://127.0.0.1:{proxy_port}"
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(base + "/toolfix/stats", timeout=1)
                break
            except OSError:
                if proxy.poll() is not None:
                    print(proxy.stderr.read(), file=sys.stderr)
                    return 1
                time.sleep(0.1)
        body = {
            "model": "qwen3-coder-xml",
            "messages": [{"role": "user", "content": "The invoice test fails. Have a look."}],
            "tools": tools,
        }
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            data = json.loads(resp.read())
        print(f"x-toolfix: {headers.get('x-toolfix')}  x-toolfix-format: {headers.get('x-toolfix-format')}")
        print(json.dumps(data["choices"][0], indent=2))
    finally:
        proxy.terminate()
        _, err = proxy.communicate(timeout=15)
        upstream.shutdown()
    print("\nproxy log (stderr):")
    print(err.rstrip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
