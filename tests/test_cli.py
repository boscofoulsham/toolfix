"""CLI tests. Subprocess tests run the real ``toolfix`` console script."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import openai
import pytest

from conftest import EXAMPLES, bind_free, free_port
from helpers import TOOLS
from toolfix import __version__
from toolfix.cli import main

BIN = shutil.which("toolfix", path=str(Path(sys.executable).parent)) or shutil.which("toolfix")


def run_bin(*args: str, timeout: float = 60) -> subprocess.CompletedProcess:
    assert BIN, "the toolfix console script is not installed in this environment"
    env = dict(os.environ, NO_COLOR="1")
    return subprocess.run([BIN, *args], capture_output=True, text=True, timeout=timeout, env=env)


# -- binary basics -------------------------------------------------------------


@pytest.mark.parametrize("cmd", [[], ["serve"], ["parse"], ["test"]])
def test_version_and_help_everywhere(cmd):
    r = run_bin(*cmd, "--version")
    assert r.returncode == 0 and r.stdout.strip() == f"toolfix {__version__}"
    r = run_bin(*cmd, "--help")
    assert r.returncode == 0 and "usage: toolfix" in r.stdout and "exit codes:" in r.stdout


def test_no_command_prints_help_and_exits_2():
    r = run_bin()
    assert r.returncode == 2 and "usage: toolfix" in r.stdout


def test_readme_example_end_to_end():
    r = run_bin("parse", str(EXAMPLES / "qwen3-coder-response.json"), "--tools", str(EXAMPLES / "tools.json"))
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "status:  repaired (2 tool calls)" in out
    assert "format:  qwen3_coder_xml" in out
    assert "after (finish_reason=tool_calls):" in out
    assert 'content: "I\'ll read the failing test first, then run it on its own."' in out
    assert 'tool_calls[0]: read_file {"path": "tests/test_invoice.py", "max_lines": 80}' in out
    assert 'tool_calls[1]: run_command {"command": "pytest tests/test_invoice.py -q", "timeout_seconds": 120}' in out
    assert "\x1b[" not in out  # no colour codes when not a TTY


def test_parse_json_output():
    r = run_bin("parse", str(EXAMPLES / "qwen3-coder-response.json"), "--tools", str(EXAMPLES / "tools.json"), "--json")
    data = json.loads(r.stdout)
    assert data["status"] == "repaired" and data["formats"] == ["qwen3_coder_xml"]
    calls = data["response"]["choices"][0]["message"]["tool_calls"]
    assert [c["function"]["name"] for c in calls] == ["read_file", "run_command"]


def test_parse_user_errors_have_no_traceback(tmp_path):
    r = run_bin("parse", str(tmp_path / "missing.json"), "--tools", str(EXAMPLES / "tools.json"))
    assert r.returncode == 2 and "response file not found" in r.stderr and "Traceback" not in r.stderr
    bad = tmp_path / "bad.json"
    bad.write_text("{nope")
    r = run_bin("parse", str(EXAMPLES / "qwen3-coder-response.json"), "--tools", str(bad))
    assert r.returncode == 2 and "is not valid JSON" in r.stderr and "Traceback" not in r.stderr
    r = run_bin("parse", "x.json")
    assert r.returncode == 2 and "--tools" in r.stderr


# -- parse in-process (for coverage) -----------------------------------------------


def write(tmp_path: Path, name: str, data) -> str:
    p = tmp_path / name
    p.write_text(data if isinstance(data, str) else json.dumps(data))
    return str(p)


def test_parse_raw_text_and_message_inputs(tmp_path, capsys):
    tools = write(tmp_path, "tools.json", {"tools": TOOLS})
    raw = write(tmp_path, "raw.txt", '[TOOL_CALLS]read_file[ARGS]{"path": "a"}')
    assert main(["parse", raw, "--tools", tools]) == 0
    assert 'tool_calls[0]: read_file {"path": "a"}' in capsys.readouterr().out
    msg = write(tmp_path, "msg.json", {"role": "assistant", "content": "plain answer"})
    assert main(["parse", msg, "--tools", tools]) == 0
    assert "unchanged" in capsys.readouterr().out


def test_parse_unparsed_exit_code(tmp_path, capsys):
    tools = write(tmp_path, "tools.json", TOOLS)
    raw = write(tmp_path, "raw.txt", '<tool_call>{"name": "read_file", "arguments": {"path": </tool_call>')
    assert main(["parse", raw, "--tools", tools]) == 3
    out = capsys.readouterr().out
    assert "status:  unparsed" in out and "notes:" in out


def test_parse_finish_reason_length_refuses_truncation(tmp_path, capsys):
    tools = write(tmp_path, "tools.json", TOOLS)
    raw = write(tmp_path, "raw.txt", '<tool_call>{"name": "read_file", "arguments": {"path": "a"}</tool_call>')
    assert main(["parse", raw, "--tools", tools, "--finish-reason", "length"]) == 3
    assert main(["parse", raw, "--tools", tools]) == 0
    capsys.readouterr()


def test_parse_output_file_is_safe_by_default(tmp_path, capsys):
    tools = write(tmp_path, "tools.json", TOOLS)
    raw = write(tmp_path, "raw.txt", '<tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call>')
    out = tmp_path / "out.json"
    out.write_text("precious")
    assert main(["parse", raw, "--tools", tools, "-o", str(out)]) == 2
    assert "already exists; pass --force" in capsys.readouterr().err
    assert out.read_text() == "precious"
    assert main(["parse", raw, "--tools", tools, "-o", str(out), "--force"]) == 0
    assert json.loads(out.read_text())["choices"][0]["finish_reason"] == "tool_calls"
    fresh = tmp_path / "fresh.json"
    assert main(["parse", raw, "--tools", tools, "-o", str(fresh)]) == 0
    assert f"wrote {fresh}" in capsys.readouterr().err


def test_parse_strict_and_no_strip_think(tmp_path, capsys):
    tools = write(tmp_path, "tools.json", TOOLS)
    raw = write(
        tmp_path, "raw.txt", '<think>x</think><tool_call>{"name": "write_file", "arguments": {"path": "a"}}</tool_call>'
    )
    assert main(["parse", raw, "--tools", tools, "--strict-schema"]) == 3
    capsys.readouterr()
    assert main(["parse", raw, "--tools", tools, "--no-strip-think", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["response"]["choices"][0]["message"]["content"] == "<think>x</think>"


def test_parse_bad_inputs(tmp_path, capsys):
    tools = write(tmp_path, "tools.json", TOOLS)
    # JSON that is neither a completion nor a message is the raw model output (review 2 L4)
    assert main(["parse", write(tmp_path, "r.json", [1, 2]), "--tools", tools]) == 0
    assert main(["parse", write(tmp_path, "r2.json", "{}"), "--tools", write(tmp_path, "t.json", {"x": 1})]) == 2
    assert main(["parse", write(tmp_path, "r3.json", "{}"), "--tools", write(tmp_path, "t2.json", [])]) == 2
    assert main(["parse", write(tmp_path, "r4.json", "{}"), "--tools", str(tmp_path / "nope.json")]) == 2
    binary = tmp_path / "bin.json"
    binary.write_bytes(b"\xff\xfe\x00")
    assert main(["parse", str(binary), "--tools", tools]) == 2
    assert main(["parse", write(tmp_path, "r5.txt", "hi"), "--tools", str(binary)]) == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err and err.count("toolfix: error:") == 5


# -- test command (against the fake upstream) -------------------------------------


def test_test_command_verdicts(fake, capsys):
    assert main(["test", "--upstream", fake.url, "--model", "qwen3-coder-xml"]) == 0
    out = capsys.readouterr().out
    assert "verdict: repaired" in out and "format:  qwen3_coder_xml" in out
    sent = fake.requests[-1]["body"]
    assert sent["tools"][0]["function"]["name"] == "read_file" and sent["stream"] is False
    assert main(["test", "--upstream", fake.url + "/v1", "--model", "native"]) == 0
    assert "verdict: native" in capsys.readouterr().out
    assert fake.requests[-1]["path"] == "/v1/chat/completions"
    assert main(["test", "--upstream", fake.url, "--model", "native-object-args"]) == 0
    assert "verdict: normalised" in capsys.readouterr().out
    assert main(["test", "--upstream", fake.url, "--model", "plain"]) == 3
    assert "verdict: no tool call" in capsys.readouterr().out
    assert main(["test", "--upstream", fake.url, "--model", "unparsable"]) == 3
    assert "verdict: unparsed" in capsys.readouterr().out


def test_test_command_json_and_api_key(fake, capsys):
    assert main(["test", "--upstream", fake.url, "--model", "hermes", "--json", "--api-key", "sk-abc"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["verdict"] == "repaired" and data["formats"] == ["hermes"]
    assert data["raw"]["choices"][0]["message"]["content"].startswith("<tool_call>")
    headers = {k.lower(): v for k, v in fake.requests[-1]["headers"].items()}
    assert headers["authorization"] == "Bearer sk-abc"


def test_test_command_upstream_errors(fake, capsys):
    assert main(["test", "--upstream", fake.url, "--model", "error-500"]) == 4
    assert "returned HTTP 500" in capsys.readouterr().err
    dead = f"http://127.0.0.1:{free_port(range(47290, 47300))}"
    assert main(["test", "--upstream", dead, "--model", "x"]) == 4
    assert "could not reach" in capsys.readouterr().err
    assert main(["test", "--upstream", "localhost:11434", "--model", "x"]) == 2
    assert "must be an http:// or https:// URL" in capsys.readouterr().err
    assert main(["test", "--upstream", fake.url, "--model", "sse-anyway"]) == 4
    assert "did not return JSON" in capsys.readouterr().err


# -- serve -----------------------------------------------------------------------


def test_serve_rejects_bad_arguments():
    r = run_bin("serve", "--upstream", "localhost:11434")
    assert r.returncode == 2 and "must be an http:// or https:// URL" in r.stderr
    for flags, msg in (
        (["--port", "70000"], "--port"),
        (["--retries", "-1"], "--retries"),
        (["--timeout", "0"], "--timeout"),
    ):
        r = run_bin("serve", "--upstream", "http://127.0.0.1:1", *flags)
        assert r.returncode == 2 and msg in r.stderr and "Traceback" not in r.stderr


def test_serve_port_in_use():
    held = bind_free()
    held.listen()
    try:
        port = held.getsockname()[1]
        r = run_bin("serve", "--upstream", "http://127.0.0.1:1", "--port", str(port))
        assert r.returncode == 2 and f"cannot listen on 127.0.0.1:{port}" in r.stderr
        assert "Traceback" not in r.stderr
    finally:
        held.close()


def test_serve_binary_end_to_end(fake):
    """The real `toolfix serve` process between the openai client and the fake upstream."""
    port = free_port()
    proc = subprocess.Popen(
        [BIN, "serve", "--upstream", fake.url, "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        base = f"http://127.0.0.1:{port}"
        deadline = time.time() + 15
        while True:
            try:
                httpx.get(base + "/toolfix/stats", timeout=1)
                break
            except httpx.HTTPError:
                if time.time() > deadline or proc.poll() is not None:
                    raise AssertionError("toolfix serve did not start") from None
                time.sleep(0.1)
        client = openai.OpenAI(base_url=base + "/v1", api_key="local", max_retries=0)
        msgs = [{"role": "user", "content": "Open the test"}]
        c = client.chat.completions.create(model="qwen3-coder-xml", messages=msgs, tools=TOOLS)
        assert c.choices[0].finish_reason == "tool_calls"
        assert json.loads(c.choices[0].message.tool_calls[0].function.arguments) == {
            "path": "tests/test_invoice.py",
            "max_lines": 80,
        }
        stream = client.chat.completions.create(model="mistral", messages=msgs, tools=TOOLS, stream=True)
        names = [
            tc.function.name
            for ch in stream
            for c2 in ch.choices
            for tc in (c2.delta.tool_calls or [])
            if tc.function.name
        ]
        assert names == ["read_file"]
        stats = httpx.get(base + "/toolfix/stats").json()
        assert stats["repaired"] == 2 and stats["streams_reemitted"] == 1
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            _, err = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, err = proc.communicate()
    lines = err.splitlines()
    assert (
        lines[0]
        == f"toolfix {__version__} listening on http://127.0.0.1:{port}/v1 -> {fake.url} (retries=1, strip-think=on)"
    )
    assert any(
        "POST /v1/chat/completions model=qwen3-coder-xml stream=no repaired format=qwen3_coder_xml calls=1 retries=0"
        in line
        for line in lines
    )
    assert any("model=mistral stream=yes repaired format=mistral calls=1" in line for line in lines)
    assert "Traceback" not in err
    assert proc.returncode == 0


def test_examples_demo_runs():
    r = subprocess.run([sys.executable, str(EXAMPLES / "demo.py")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "x-toolfix: repaired  x-toolfix-format: qwen3_coder_xml" in r.stdout
    assert '"finish_reason": "tool_calls"' in r.stdout
    assert "repaired format=qwen3_coder_xml calls=1 retries=0" in r.stdout


def test_serve_port_zero_prints_the_real_port(fake):
    proc = subprocess.Popen(
        [BIN, "serve", "--upstream", fake.url, "--port", "0", "--quiet"], stderr=subprocess.PIPE, text=True
    )
    try:
        banner = proc.stderr.readline()
        port = int(banner.split("http://127.0.0.1:")[1].split("/")[0])
        assert port > 0
        assert httpx.get(f"http://127.0.0.1:{port}/toolfix/stats", timeout=5).json()["requests"] == 1
    finally:
        proc.send_signal(signal.SIGINT)
        proc.communicate(timeout=15)
    assert proc.returncode == 0


# -- review round 2 regressions ------------------------------------------------


def test_parse_raw_text_that_is_json(tmp_path, capsys):
    # review 2 L4: a saved Llama bare-JSON reply
    tools = write(tmp_path, "tools.json", TOOLS)
    raw = write(tmp_path, "plainbare.txt", '{"name": "read_file", "parameters": {"path": "a.py"}}\n')
    assert main(["parse", raw, "--tools", tools]) == 0
    assert 'tool_calls[0]: read_file {"path": "a.py"}' in capsys.readouterr().out


def test_parse_reads_bytes_so_crlf_reaches_the_parser(tmp_path, capsys):
    # review 2 H3: text-mode reading turned CRLF into LF and hid the bug
    tools = write(tmp_path, "tools.json", TOOLS)
    raw = tmp_path / "crlf.txt"
    raw.write_bytes(
        b"Two lines of prose.\r\nI'll run it.\r\n<tool_call>\r\n<function=run_command>\r\n<parameter=command>\r\ndir\r\n"
        b"</parameter>\r\n</function>\r\n</tool_call>"
    )
    assert main(["parse", str(raw), "--tools", tools, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    msg = data["response"]["choices"][0]["message"]
    assert msg["content"] == "Two lines of prose.\r\nI'll run it."  # CRLF reached the parser
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"command": "dir"}


def test_parse_reasoning_flag(tmp_path, capsys):
    # review 2 M1: a lone </think> is only reasoning with --reasoning lone-close
    tools = write(tmp_path, "tools.json", TOOLS)
    raw = write(tmp_path, "r.txt", "The reasoning ends at the </think> tag, so the rest is the answer.")
    assert main(["parse", raw, "--tools", tools]) == 0
    assert "unchanged" in capsys.readouterr().out
    assert main(["parse", raw, "--tools", tools, "--reasoning", "lone-close"]) == 0
    assert "think-stripped" in capsys.readouterr().out
