"""End-to-end: official openai client -> toolfix proxy (uvicorn) -> fake upstream."""

from __future__ import annotations

import json
import time

import httpx
import openai
import pytest

from helpers import TOOLS
from toolfix.proxy import upstream_url
from toolfix.sse import parse_sse

MESSAGES = [{"role": "user", "content": "Open src/app.py"}]

FORMAT_MODELS = {
    "hermes": ("read_file", {"path": "src/app.py"}, "hermes"),
    "qwen3-coder-xml": ("read_file", {"path": "tests/test_invoice.py", "max_lines": 80}, "qwen3_coder_xml"),
    "mistral": ("read_file", {"path": "src/app.py"}, "mistral"),
    "mistral-v11": ("read_file", {"path": "src/app.py"}, "mistral"),
    "llama-json": ("read_file", {"path": "src/app.py"}, "bare_json"),
    "llama-python-tag": ("read_file", {"path": "src/app.py"}, "llama_json"),
    "fenced": ("read_file", {"path": "src/app.py"}, "fenced_json"),
    "deepseek-v31": ("read_file", {"path": "src/app.py"}, "deepseek"),
    "harmony": ("read_file", {"path": "src/app.py"}, "harmony"),
    "gemma4": ("read_file", {"path": "src/app.py", "max_lines": 50}, "gemma"),
    "pythonic": ("read_file", {"path": "src/app.py", "max_lines": 50}, "pythonic"),
    "think-only-call": ("read_file", {"path": "src/app.py"}, "hermes@reasoning"),
    "reasoning-field-call": (
        "read_file",
        {"path": "tests/test_invoice.py", "max_lines": 80},
        "qwen3_coder_xml@reasoning",
    ),
}


def client(proxy) -> openai.OpenAI:
    return openai.OpenAI(base_url=proxy.url + "/v1", api_key="sk-local-test", max_retries=0, timeout=20)


@pytest.mark.parametrize("model", sorted(FORMAT_MODELS))
def test_non_streaming_repair_via_openai_client(proxy, model):
    name, args, fmt = FORMAT_MODELS[model]
    raw = client(proxy).chat.completions.with_raw_response.create(model=model, messages=MESSAGES, tools=TOOLS)
    assert raw.headers["x-toolfix"] == "repaired"
    assert raw.headers["x-toolfix-format"] == fmt
    completion = raw.parse()
    choice = completion.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert len(choice.message.tool_calls) == 1
    tc = choice.message.tool_calls[0]
    assert tc.type == "function" and tc.id
    assert tc.function.name == name
    assert json.loads(tc.function.arguments) == args


@pytest.mark.parametrize("model", sorted(FORMAT_MODELS))
def test_streaming_repair_via_openai_client(proxy, fake, model):
    name, args, _ = FORMAT_MODELS[model]
    stream = client(proxy).chat.completions.create(
        model=model, messages=MESSAGES, tools=TOOLS, stream=True, stream_options={"include_usage": True}
    )
    content = ""
    calls: dict[int, dict] = {}
    finish = None
    usage = None
    for chunk in stream:
        if chunk.usage:
            usage = chunk.usage
        for ch in chunk.choices:
            if ch.delta.content:
                content += ch.delta.content
            for tc in ch.delta.tool_calls or []:
                slot = calls.setdefault(tc.index, {"id": None, "name": "", "arguments": ""})
                if tc.id:
                    slot["id"] = tc.id
                if tc.function and tc.function.name:
                    slot["name"] += tc.function.name
                if tc.function and tc.function.arguments:
                    slot["arguments"] += tc.function.arguments
            if ch.finish_reason:
                finish = ch.finish_reason
    assert finish == "tool_calls"
    assert list(calls) == [0]
    assert calls[0]["name"] == name and calls[0]["id"]
    assert json.loads(calls[0]["arguments"]) == args
    assert usage is not None and usage.total_tokens == 70
    # the upstream was asked for a non-streaming reply, without stream_options
    sent = fake.requests[-1]["body"]
    assert sent["stream"] is False and "stream_options" not in sent


def test_prose_is_kept(proxy):
    c = client(proxy).chat.completions.create(model="qwen3-coder-xml", messages=MESSAGES, tools=TOOLS)
    assert c.choices[0].message.content == "I'll read the failing test first."


def test_native_and_plain_pass_unchanged(proxy):
    raw = client(proxy).chat.completions.with_raw_response.create(model="native", messages=MESSAGES, tools=TOOLS)
    assert raw.headers["x-toolfix"] == "unchanged"
    c = raw.parse()
    assert c.choices[0].message.tool_calls[0].id == "call_native1"
    raw = client(proxy).chat.completions.with_raw_response.create(model="plain", messages=MESSAGES, tools=TOOLS)
    assert raw.headers["x-toolfix"] == "unchanged"
    assert raw.parse().choices[0].message.content == "The file defines a small web app."


def test_native_object_and_bad_json_arguments_normalised(proxy):
    for model, expected in (
        ("native-object-args", {"path": "a.py"}),
        ("native-bad-json", {"path": "a.py", "max_lines": 20}),
    ):
        raw = client(proxy).chat.completions.with_raw_response.create(model=model, messages=MESSAGES, tools=TOOLS)
        assert raw.headers["x-toolfix"] == "normalised"
        assert json.loads(raw.parse().choices[0].message.tool_calls[0].function.arguments) == expected


def test_unparsed_and_unknown_tool_untouched(proxy):
    for model in ("unparsable", "unknown-tool"):
        raw = client(proxy).chat.completions.with_raw_response.create(model=model, messages=MESSAGES, tools=TOOLS)
        assert raw.headers["x-toolfix"] == "unparsed"
        c = raw.parse()
        assert c.choices[0].message.tool_calls is None
        assert c.choices[0].message.content.startswith("<tool_call>")


def test_requests_without_tools_are_untouched(proxy):
    raw = client(proxy).chat.completions.with_raw_response.create(model="hermes", messages=MESSAGES)
    assert "x-toolfix" not in raw.headers
    assert raw.headers["x-upstream"] == "fake"
    assert raw.parse().choices[0].message.content.startswith("<tool_call>")


def test_tool_choice_none_is_untouched(proxy):
    raw = client(proxy).chat.completions.with_raw_response.create(
        model="hermes", messages=MESSAGES, tools=TOOLS, tool_choice="none"
    )
    assert "x-toolfix" not in raw.headers


def test_stream_without_tools_passes_through(proxy, fake):
    stream = client(proxy).chat.completions.create(model="plain", messages=MESSAGES, stream=True)
    text = "".join(ch.delta.content or "" for chunk in stream for ch in chunk.choices)
    assert text == "Hello there"
    assert fake.requests[-1]["body"]["stream"] is True


def test_retry_on_empty_reply(proxy, fake):
    raw = client(proxy).chat.completions.with_raw_response.create(
        model="empty-then-call", messages=MESSAGES, tools=TOOLS
    )
    assert raw.headers["x-toolfix"] == "repaired"
    assert raw.headers["x-toolfix-retries"] == "1"
    assert fake.counters["empty-then-call"] == 2
    assert fake.requests[0]["body"] == fake.requests[1]["body"]  # identical request
    assert proxy.app.stats.retries == 1


def test_retries_are_bounded(make_proxy, fake):
    p = make_proxy(retries=2)
    c = client(p).chat.completions.create(model="always-empty", messages=MESSAGES, tools=TOOLS)
    assert c.choices[0].message.content == ""
    assert fake.counters["always-empty"] == 3
    assert p.app.stats.empty_after_retries == 1
    fake.reset()
    p0 = make_proxy(retries=0)
    client(p0).chat.completions.create(model="always-empty", messages=MESSAGES, tools=TOOLS)
    assert fake.counters["always-empty"] == 1


def test_upstream_5xx_passed_through(proxy):
    with pytest.raises(openai.InternalServerError) as info:
        client(proxy).chat.completions.create(model="error-500", messages=MESSAGES, tools=TOOLS)
    assert info.value.status_code == 500
    assert "model crashed" in str(info.value)
    r = httpx.post(
        proxy.url + "/v1/chat/completions", json={"model": "error-500", "messages": [], "tools": TOOLS, "stream": True}
    )
    assert r.status_code == 500 and r.json()["error"]["message"] == "model crashed"


def test_upstream_timeout_gives_504(make_proxy):
    p = make_proxy(timeout=1.0)
    r = httpx.post(p.url + "/v1/chat/completions", json={"model": "slow", "messages": [], "tools": TOOLS}, timeout=20)
    assert r.status_code == 504
    assert r.json()["error"]["type"] == "upstream_timeout"
    r = httpx.post(p.url + "/v1/chat/completions", json={"model": "slow", "messages": []}, timeout=20)
    assert r.status_code == 504


def test_upstream_unreachable_gives_502(make_proxy):
    from conftest import free_port

    dead = f"http://127.0.0.1:{free_port(range(47290, 47300))}"
    p = make_proxy(upstream_url=dead)
    for path, body in (("/v1/chat/completions", {"model": "x", "messages": [], "tools": TOOLS}), ("/v1/models", None)):
        r = httpx.post(p.url + path, json=body) if body else httpx.get(p.url + path)
        assert r.status_code == 502
        assert r.json()["error"]["type"] == "upstream_unreachable"
    assert p.app.stats.upstream_errors == 2
    lines = p.wait_for_log("502 GET /v1/models")
    assert f"502 POST /v1/chat/completions model=x upstream error: could not connect to upstream {dead}" in lines[0]
    assert f"502 GET /v1/models upstream error: could not connect to upstream {dead}" in lines[1]


def test_other_paths_and_headers_pass_through(proxy):
    r = httpx.get(proxy.url + "/v1/models")
    assert r.status_code == 200 and {m["id"] for m in r.json()["data"]} >= {"hermes", "native"}
    r = httpx.post(
        proxy.url + "/echo/x?q=1&b=2",
        content=b"raw body \xe2\x9c\x93",
        headers={"Authorization": "Bearer sk-secret-xyz", "X-Custom": "kept"},
    )
    echoed = r.json()
    assert echoed["path"] == "/echo/x?q=1&b=2"
    assert echoed["body"] == "raw body ✓"
    headers = {k.lower(): v for k, v in echoed["headers"].items()}
    assert headers["authorization"] == "Bearer sk-secret-xyz"
    assert headers["x-custom"] == "kept"
    assert r.headers["x-upstream"] == "fake"
    r = httpx.get(proxy.url + "/nope")
    assert r.status_code == 404


def test_auth_header_reaches_upstream_on_chat_path_and_is_never_logged(proxy, fake):
    client(proxy).chat.completions.create(model="hermes", messages=MESSAGES, tools=TOOLS)
    headers = {k.lower(): v for k, v in fake.requests[-1]["headers"].items()}
    assert headers["authorization"] == "Bearer sk-local-test"
    log = "\n".join(proxy.wait_for_log("model=hermes"))
    assert "model=hermes" in log
    assert "sk-local-test" not in log
    assert "src/app.py" not in log  # no content without --log-content


def test_gzip_upstream_is_decoded(proxy):
    raw = client(proxy).chat.completions.with_raw_response.create(model="gzip-hermes", messages=MESSAGES, tools=TOOLS)
    assert raw.headers["x-toolfix"] == "repaired"
    assert "content-encoding" not in raw.headers
    r = httpx.get(proxy.url + "/gzip")
    assert r.json() == {"compressed": True}


def test_upstream_that_streams_anyway(proxy):
    c = client(proxy).chat.completions.create(model="sse-anyway", messages=MESSAGES, tools=TOOLS)
    assert c.choices[0].message.tool_calls[0].function.name == "read_file"


def test_raw_sse_is_valid(proxy):
    r = httpx.post(
        proxy.url + "/v1/chat/completions",
        json={"model": "hermes", "messages": MESSAGES, "tools": TOOLS, "stream": True},
    )
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["x-toolfix"] == "repaired"
    events = parse_sse(r.content)
    assert events[-1] == "[DONE]"
    assert all(isinstance(e, dict) and e["object"] == "chat.completion.chunk" for e in events[:-1])
    assert r.content.endswith(b"data: [DONE]\n\n")


def test_non_json_bodies_pass_through(proxy):
    r = httpx.post(
        proxy.url + "/v1/chat/completions", content=b"not json", headers={"content-type": "application/json"}
    )
    assert r.status_code == 400 and r.json()["error"]["message"] == "bad json"


def test_stats_and_log_lines(proxy):
    cl = client(proxy)
    cl.chat.completions.create(model="hermes", messages=MESSAGES, tools=TOOLS)
    cl.chat.completions.create(model="unparsable", messages=MESSAGES, tools=TOOLS)
    cl.chat.completions.create(model="native-object-args", messages=MESSAGES, tools=TOOLS)
    cl.chat.completions.create(model="plain", messages=MESSAGES)
    stats = httpx.get(proxy.url + "/toolfix/stats").json()
    assert stats["repaired"] == 1 and stats["unparsed"] == 1 and stats["normalised"] == 1
    assert stats["formats"] == {"hermes": 1}
    assert stats["tool_requests"] == 3 and stats["chat_completions"] == 4
    assert stats["version"] == "0.1.0"
    log = proxy.wait_for_log("no tools, passthrough")
    assert len(log) == 4
    assert (
        "toolfix: 200 POST /v1/chat/completions model=hermes stream=no repaired format=hermes calls=1 retries=0"
        in log[0]
    )
    assert "unparsed" in log[1]
    assert "no tools, passthrough" in log[3]


def test_log_content_flag(make_proxy):
    p = make_proxy(log_content=True)
    client(p).chat.completions.create(model="hermes", messages=MESSAGES, tools=TOOLS)
    log = "\n".join(p.wait_for_log("tool_calls after:"))
    assert "content before:" in log and "tool_calls after:" in log and "src/app.py" in log


def test_quiet_flag(make_proxy):
    p = make_proxy(quiet=True)
    client(p).chat.completions.create(model="hermes", messages=MESSAGES, tools=TOOLS)
    time.sleep(0.3)
    assert p.log.getvalue() == ""


def test_upstream_url_joining():
    assert upstream_url("http://h:1", "/v1/chat/completions") == "http://h:1/v1/chat/completions"
    assert upstream_url("http://h:1/v1", "/v1/chat/completions") == "http://h:1/v1/chat/completions"
    assert upstream_url("http://h:1/v1/", "/v1/models", "a=1") == "http://h:1/v1/models?a=1"
    assert upstream_url("http://h:1/api", "/v1/models") == "http://h:1/api/v1/models"
    assert upstream_url("http://h:1/v1", "/chat/completions") == "http://h:1/v1/chat/completions"


def test_upstream_with_v1_suffix_and_client_without_v1(make_proxy, fake):
    p = make_proxy(upstream_url=fake.url + "/v1")
    c = openai.OpenAI(base_url=p.url, api_key="x", max_retries=0)  # client calls /chat/completions
    out = c.chat.completions.create(model="hermes", messages=MESSAGES, tools=TOOLS)
    assert out.choices[0].message.tool_calls[0].function.name == "read_file"
    assert fake.requests[-1]["path"] == "/v1/chat/completions"
    out = openai.OpenAI(base_url=p.url + "/v1", api_key="x", max_retries=0).chat.completions.create(
        model="hermes", messages=MESSAGES, tools=TOOLS
    )
    assert fake.requests[-1]["path"] == "/v1/chat/completions"


def test_strict_schema_and_no_strip_think_flags(make_proxy):
    p = make_proxy(strip_think=False)
    c = client(p).chat.completions.create(model="think-only-call", messages=MESSAGES, tools=TOOLS)
    assert c.choices[0].message.tool_calls  # still recovered
    assert c.choices[0].message.content.startswith("<think>")


def test_model_name_is_sanitised_in_log(proxy):
    httpx.post(
        proxy.url + "/v1/chat/completions",
        json={"model": "evil\x1b[31m name\n", "messages": MESSAGES, "tools": TOOLS},
    )
    line = proxy.wait_for_log("model=evil")[-1]
    assert "model=evil?[31m?name?" in line and "\x1b" not in line


def test_think_stripped_header(proxy, fake):
    raw = client(proxy).chat.completions.with_raw_response.create(model="think-plain", messages=MESSAGES, tools=TOOLS)
    assert raw.headers["x-toolfix"] == "think-stripped"
    assert raw.parse().choices[0].message.content == "Plain answer."


def test_error_body_with_status_200_reaches_streaming_client(proxy):
    with pytest.raises(openai.APIError) as info:
        list(client(proxy).chat.completions.create(model="error-200", messages=MESSAGES, tools=TOOLS, stream=True))
    assert "model not loaded" in str(info.value)
    raw = client(proxy).chat.completions.with_raw_response.create(model="error-200", messages=MESSAGES, tools=TOOLS)
    assert raw.headers["x-toolfix"] == "skipped"
    assert json.loads(raw.text)["error"]["message"] == "model not loaded"


# -- review round 1 regressions ------------------------------------------------


def _wait_event(fake, model, timeout=8.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        for m, outcome in list(fake.events):
            if m == model:
                return outcome
        time.sleep(0.05)
    return None


def test_client_disconnect_cancels_buffered_tool_request(proxy, fake):
    # review M1: a Stop in the agent must stop the model server
    with pytest.raises(httpx.ReadTimeout):
        httpx.post(
            proxy.url + "/v1/chat/completions",
            json={"model": "slow-cancel", "messages": [], "tools": TOOLS, "stream": True},
            timeout=httpx.Timeout(0.7),
        )
    assert _wait_event(fake, "slow-cancel") == "aborted"
    lines = proxy.wait_for_log("client disconnected, upstream request cancelled")
    assert any("client disconnected, upstream request cancelled" in line for line in lines)
    assert proxy.app.stats.client_disconnects == 1


def test_client_disconnect_cancels_passthrough_stream(proxy, fake):
    with httpx.stream(
        "POST", proxy.url + "/v1/chat/completions", json={"model": "stream-slow", "messages": [], "stream": True}
    ) as r:
        for _ in r.iter_raw():
            break  # read one chunk, then hang up
    assert _wait_event(fake, "stream-slow") == "aborted"


def test_no_shared_cookie_jar_and_no_injected_headers(proxy, fake):
    # review M2
    r = httpx.get(proxy.url + "/cookie")
    assert r.headers["set-cookie"].startswith("session=abc123")  # relayed to the client
    echoed = httpx.get(proxy.url + "/echo/after").json()
    headers = {k.lower(): v for k, v in echoed["headers"].items()}
    assert "cookie" not in headers
    with httpx.Client() as c:
        c.headers.clear()
        echoed = c.get(proxy.url + "/echo/bare", headers={"Cookie": "mine=1"}).json()
    headers = {k.lower(): v for k, v in echoed["headers"].items()}
    assert headers["cookie"] == "mine=1"
    assert "accept-encoding" not in headers and "user-agent" not in headers


def test_body_on_delete_and_get_is_forwarded(proxy):
    # review L2
    r = httpx.request("DELETE", proxy.url + "/v1/files/abc", content=b"x")
    assert r.status_code == 200 and r.json() == {"method": "DELETE", "path": "/v1/files/abc", "body": "x"}
    r = httpx.request("GET", proxy.url + "/echo/withbody", content=b"payload")
    assert r.status_code == 200 and r.json()["body"] == "payload"


def test_usage_sums_all_attempts(proxy, fake):
    # review L3: usage reports the compute of the retry too
    c = client(proxy).chat.completions.create(model="empty-then-call", messages=MESSAGES, tools=TOOLS)
    assert c.usage.total_tokens == 140 and c.usage.prompt_tokens == 100


def test_keepalive_comments_while_buffering(make_proxy, fake):
    # review L4: streaming clients get SSE comments instead of silence
    p = make_proxy(keepalive=0.5)
    with httpx.stream(
        "POST", p.url + "/v1/chat/completions", json={"model": "slow", "messages": [], "tools": TOOLS, "stream": True}
    ) as r:
        body = b"".join(r.iter_raw())
    assert r.status_code == 200
    assert body.startswith(b": keep-alive\n\n")
    events = parse_sse(body)
    assert events[-1] == "[DONE]" and events[0]["object"] == "chat.completion.chunk"
    # the openai client ignores the comments
    stream = client(p).chat.completions.create(model="slow", messages=MESSAGES, tools=TOOLS, stream=True)
    text = "".join(ch.delta.content or "" for chunk in stream for ch in chunk.choices)
    assert text == "The file defines a small web app."


def test_keepalive_then_upstream_error_becomes_error_event(make_proxy, fake):
    p = make_proxy(keepalive=0.3)
    with pytest.raises(openai.APIError) as info:
        list(client(p).chat.completions.create(model="slow-500", messages=MESSAGES, tools=TOOLS, stream=True))
    assert "model crashed late" in str(info.value)


def test_keepalive_disabled_keeps_plain_response(make_proxy, fake):
    p = make_proxy(keepalive=0)
    r = httpx.post(
        p.url + "/v1/chat/completions", json={"model": "slow", "messages": [], "tools": TOOLS, "stream": True}
    )
    assert not r.content.startswith(b":") and r.headers["x-toolfix"] == "unchanged"


def test_unchanged_response_is_byte_identical(proxy, fake):
    body = {"model": "plain-compact", "messages": MESSAGES, "tools": TOOLS}
    direct = httpx.post(fake.url + "/v1/chat/completions", json=body).content
    via = httpx.post(proxy.url + "/v1/chat/completions", json=body)
    assert via.headers["x-toolfix"] == "unchanged" and via.content == direct
    body["model"] = "unparsable"
    direct = httpx.post(fake.url + "/v1/chat/completions", json=body).content
    via = httpx.post(proxy.url + "/v1/chat/completions", json=body)
    assert via.headers["x-toolfix"] == "unparsed" and via.content == direct


def test_crlf_through_the_proxy_raw_bytes(proxy, fake):
    # review 2 H3: the proxy path, upstream bytes carry \r\n escapes
    raw = httpx.post(fake.url + "/v1/chat/completions", json={"model": "qwen-xml-crlf"}).content
    assert b"\\r\\n<tool_call>" in raw
    c = client(proxy).chat.completions.create(model="qwen-xml-crlf", messages=MESSAGES, tools=TOOLS)
    assert c.choices[0].message.content == "I'll run it."
    assert json.loads(c.choices[0].message.tool_calls[0].function.arguments) == {"command": "dir"}
    stream = client(proxy).chat.completions.create(model="qwen-xml-crlf", messages=MESSAGES, tools=TOOLS, stream=True)
    content, args = "", ""
    for chunk in stream:
        for ch in chunk.choices:
            content += ch.delta.content or ""
            for tc in ch.delta.tool_calls or []:
                args += tc.function.arguments or ""
    assert content == "I'll run it." and json.loads(args) == {"command": "dir"}


# -- review round 3 regressions ------------------------------------------------


def test_short_upstream_body_is_truncated_not_crashed(proxy, fake):
    # review 3 L3: the client sees a truncated body; toolfix logs one line
    with pytest.raises(httpx.RemoteProtocolError):
        httpx.get(proxy.url + "/short")
    lines = proxy.wait_for_log("GET /short upstream stream broke")
    assert any("upstream stream broke: RemoteProtocolError" in line for line in lines)


@pytest.mark.parametrize("model", ["surrogate", "surrogate-think"])
def test_lone_surrogate_in_upstream_reply(proxy, model):
    # review 3 L1: no 500 when the (valid JSON) reply holds a lone surrogate
    for stream in (False, True):
        r = httpx.post(
            proxy.url + "/v1/chat/completions",
            json={"model": model, "messages": MESSAGES, "tools": TOOLS, "stream": stream},
        )
        assert r.status_code == 200
        if stream:
            events = parse_sse(r.content)
            assert events[-1] == "[DONE]"
        else:
            r.json()


def test_log_line_is_written_before_the_response_completes(proxy):
    # review 3 N5: no waiting needed, the line exists once the client has the reply
    client(proxy).chat.completions.create(model="hermes", messages=MESSAGES, tools=TOOLS)
    assert "model=hermes stream=no repaired" in proxy.log.getvalue()
    httpx.get(proxy.url + "/v1/models")
    assert "GET /v1/models passthrough" in proxy.log.getvalue()
