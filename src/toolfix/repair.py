"""Repair a chat completion response given the request that produced it.

Pure functions, no I/O: :func:`repair_response` takes the request body and the
upstream response body (both decoded JSON) and returns a new response plus an
account of what changed. The proxy, the ``parse`` command and the tests all
go through this one function.
"""

from __future__ import annotations

import secrets
import string
from dataclasses import dataclass, field
from typing import Any

from .formats import (
    Call,
    Context,
    Extraction,
    call_markup,
    extract,
    extract_tagged,
    find_think_regions,
    mask,
    removal_span,
)
from .jsonrepair import JSONRepairError, loads
from .jsontext import dumps, load_json
from .schema import ToolIndex, coerce, tools_from_request, validate

__all__ = ["Options", "Outcome", "is_tool_request", "make_call_id", "repair_response"]

_ALNUM = string.ascii_letters + string.digits

#: finish reasons that mean the reply was cut off before the model finished.
#: ``length`` is the OpenAI value (max_tokens); ``max_tokens`` and
#: ``content_filter`` are other servers' and moderation cut-offs.
TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens", "content_filter"})


def make_call_id(fmt: str = "") -> str:
    """Return a tool call id: ``call_<24 random chars>``.

    Mistral chat templates reject ids that are not exactly 9 alphanumeric
    characters (see the vLLM tool calling docs), so calls recovered from the
    Mistral format get a 9-character id instead.
    """
    if fmt == "mistral":
        return "".join(_ALNUM[b % 62] for b in secrets.token_bytes(9))
    return "call_" + "".join(_ALNUM[b % 62] for b in secrets.token_bytes(24))


@dataclass
class Options:
    strip_think: bool = True
    #: "leading" (a complete leading <think>...</think>) or "lone-close"
    #: (also a lone leading </think>, DeepSeek-R1 style); see formats.REASONING_MODES
    reasoning: str = "leading"
    #: leave the response alone if repaired arguments fail schema validation
    strict_schema: bool = False


@dataclass
class Outcome:
    response: dict[str, Any]
    #: "skipped" (not a tool request), "unchanged", "repaired", "normalised",
    #: "unparsed" or "think-stripped"
    status: str = "unchanged"
    formats: list[str] = field(default_factory=list)
    calls: int = 0
    notes: list[str] = field(default_factory=list)
    #: no tool calls and no visible content: a candidate for a retry
    empty: bool = False
    #: per choice index: spans deleted from the original ``content``
    removed: dict[int, list[tuple[int, int]]] = field(default_factory=dict)
    #: per choice index: spans of recovered call markup in the original ``content``
    call_spans: dict[int, list[tuple[int, int]]] = field(default_factory=dict)
    #: set when repairing raised (``MemoryError``, or a bug): the response is
    #: then the one given, untouched, and ``status`` is ``"unparsed"``
    error: str | None = None

    @property
    def changed(self) -> bool:
        return self.status in {"repaired", "normalised", "think-stripped"}

    def header(self) -> str | None:
        """Value for the ``x-toolfix`` response header (``None`` when skipped)."""
        return None if self.status == "skipped" else self.status


def _wants_json_output(request: dict[str, Any]) -> bool:
    """True when the client asked for JSON output (``response_format``)."""
    fmt = request.get("response_format")
    return isinstance(fmt, dict) and fmt.get("type") in {"json_object", "json_schema"}


def is_tool_request(request: Any) -> bool:
    """True when the request defines tools and does not forbid calling them."""
    if not isinstance(request, dict):
        return False
    defs, _ = tools_from_request(request)
    if not defs:
        return False
    choice = request.get("tool_choice", request.get("function_call"))
    return choice != "none"


def _content_text(message: dict[str, Any]) -> str | None:
    content = message.get("content")
    return content if isinstance(content, str) else None


def _cut(text: str, spans: list[tuple[int, int]]) -> str:
    """Remove ``spans`` (may overlap) from ``text``."""
    if not spans:
        return text
    spans = sorted(spans)
    out: list[str] = []
    pos = 0
    for a, b in spans:
        if a > pos:
            out.append(text[pos:a])
        pos = max(pos, b)
    out.append(text[pos:])
    return "".join(out)


def _reasoning_span(content: str, region: tuple[int, int, int, int]) -> tuple[int, int]:
    """The leading reasoning block plus the line breaks right after it."""
    start, end, _, _ = region
    while end < len(content) and content[end] in "\r\n":
        end += 1
    return start, end


def _merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _finalise_args(call: Call, tools: ToolIndex, notes: list[str]) -> tuple[dict[str, Any], list[str]]:
    schema = tools.schema(call.name)
    args, changes = coerce(call.arguments, schema)
    for change in changes:
        notes.append(f"{call.name}: coerced {change}")
    return args, validate(args, schema)


def _tool_call_obj(name: str, args: Any, fmt: str) -> dict[str, Any]:
    return {
        "id": make_call_id(fmt),
        "type": "function",
        "function": {"name": name, "arguments": dumps(args)},
    }


class _ChoiceResult:
    def __init__(self) -> None:
        self.status = "unchanged"
        self.formats: list[str] = []
        self.calls = 0
        self.empty = False
        #: spans deleted from the original content (the only edits made)
        self.removed: list[tuple[int, int]] = []
        #: spans of the recovered call markup in the original content
        self.call_spans: list[tuple[int, int]] = []


def _native_args(raw: Any, i: int, notes: list[str], truncated: bool = False) -> tuple[Any, bool, bool]:
    """Decode a native ``arguments`` value. Returns ``(args, changed, failed)``.

    ``truncated``: the reply was cut off (``finish_reason: length``), so
    missing or broken arguments may be incomplete and are not repaired.
    """
    if isinstance(raw, (dict, list)):
        notes.append(f"tool_calls[{i}]: arguments were an object, not a JSON string")
        return raw, True, False
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if truncated:
            notes.append(f"tool_calls[{i}]: empty arguments in a cut-off reply; not replaced")
            return None, False, True
        notes.append(f"tool_calls[{i}]: empty arguments replaced with {{}}")
        return {}, True, False
    if not isinstance(raw, str):
        return None, False, True
    changed = False
    try:
        # numbers keep their text, at any depth (see jsontext)
        args: Any = load_json(raw)
    except ValueError:
        try:
            args, fixed = loads(raw, allow_truncated=not truncated)
        except JSONRepairError as exc:
            notes.append(f"tool_calls[{i}]: arguments are not valid JSON and could not be repaired ({exc})")
            return None, False, True
        changed = True
        notes.append(f"tool_calls[{i}]: repaired arguments ({', '.join(fixed)})")
    if isinstance(args, str) and args.strip()[:1] == "{":
        try:
            inner, _ = loads(args)
        except JSONRepairError:
            inner = None
        if isinstance(inner, dict):
            notes.append(f"tool_calls[{i}]: arguments were double-encoded")
            return inner, True, False
    return args, changed, False


def _repair_native(
    message: dict[str, Any], tools: ToolIndex, notes: list[str], res: _ChoiceResult, truncated: bool = False
) -> None:
    """Normalise tool calls the server already parsed (object or invalid JSON arguments)."""
    calls = message["tool_calls"]
    any_changed = False
    any_failed = False
    new_calls = []
    for i, tc in enumerate(calls):
        if not isinstance(tc, dict):
            new_calls.append(tc)
            continue
        tc = dict(tc)
        fn = dict(tc.get("function") or {})
        changed = False
        if not tc.get("id"):
            tc["id"] = make_call_id()
            changed = True
            notes.append(f"tool_calls[{i}]: added missing id")
        if tc.get("type") != "function":
            tc["type"] = "function"
            changed = True
        name = fn.get("name")
        resolved = tools.resolve(name)
        if resolved and resolved != name:
            fn["name"] = resolved
            changed = True
            notes.append(f"tool_calls[{i}]: name {name!r} -> {resolved!r}")
        args, args_changed, failed = _native_args(fn.get("arguments"), i, notes, truncated)
        any_failed = any_failed or failed
        if not failed and resolved and isinstance(args, dict):
            # coerce copies what it changes, so the original reply is never touched
            args, changes = coerce(args, tools.schema(resolved))
            if changes:
                args_changed = True
                notes.extend(f"tool_calls[{i}] {resolved}: coerced {c}" for c in changes)
        if args_changed:
            fn["arguments"] = dumps(args)
            changed = True
        tc["function"] = fn
        new_calls.append(tc)
        any_changed = any_changed or changed
    if any_changed:
        message["tool_calls"] = new_calls
        res.status = "normalised"
    elif any_failed:
        res.status = "unparsed"
    res.calls = len(calls)


Region = tuple[int, int, int, int]


def _shifted(ex: Extraction, offset: int) -> Extraction:
    """``ex`` with every position moved by ``offset`` (it was found in a slice)."""
    if offset:
        for c in ex.calls:
            c.start += offset
            c.end += offset
        for f in ex.failures:
            f.start += offset
        ex.extra_spans = [(a + offset, b + offset) for a, b in ex.extra_spans]
    return ex


def _search(content: str, ctx: Context, mode: str) -> tuple[Extraction, bool, list[Region]]:
    """Find calls, then decide what (if anything) is leading reasoning.

    Calls are parsed on the raw content first, so a ``</think>`` inside a
    call's arguments can never be taken for the end of reasoning. Returns
    ``(extraction, found_inside_reasoning, reasoning_regions)``.
    """
    regions = find_think_regions(content, mode)
    raw = extract(content, ctx)
    if raw:
        # A region whose closing tag lies inside a parsed call is not reasoning.
        regions = [r for r in regions if not any(c.start <= r[3] < c.end for c in raw.calls)]
        starts = [c.start for c in raw.calls] + [f.start for f in raw.failures]
        if not any(a <= pos < b for pos in starts for a, b, _, _ in regions):
            return raw, False, regions
    if not regions:
        return raw, False, regions
    # The reply after the leading reasoning block is parsed as a reply of its
    # own, so a call that starts right after </think> (or <channel|>, or
    # [/THINK]) on the same line starts that reply cleanly. This is Google's
    # documented Gemma 4 thinking + tool call output (L1, review 4).
    _, r_end, inner_start, inner_end = regions[0]
    visible = content[r_end:]
    ex = _shifted(extract(visible, ctx), r_end)
    if ex or visible.strip():
        return ex, False, regions
    # Nothing visible besides reasoning: a model sometimes emits its call
    # inside <think> and stops (vllm-project/vllm#39056). Only explicit tagged
    # formats are trusted there; bare JSON in reasoning is usually an example.
    ex = _shifted(extract_tagged(content[inner_start:inner_end], ctx), inner_start)
    return ex, bool(ex), regions


def _repair_choice(
    choice: dict[str, Any],
    tools: ToolIndex,
    api_style: str,
    opts: Options,
    notes: list[str],
    allow_whole: bool = True,
) -> _ChoiceResult:
    res = _ChoiceResult()
    message = choice.get("message")
    if not isinstance(message, dict):
        return res
    content = _content_text(message)
    finish = choice.get("finish_reason")
    truncated = isinstance(finish, str) and finish in TRUNCATED_FINISH_REASONS
    ctx = Context(tools, allow_truncated=not truncated, allow_whole=allow_whole)

    native = message.get("tool_calls")
    if isinstance(native, list) and native:
        _repair_native(message, tools, notes, res, truncated)
        if res.status != "unparsed" and finish in (None, "stop"):
            choice["finish_reason"] = "tool_calls"
            res.status = "normalised"
        if content and opts.strip_think:
            regions = find_think_regions(content, opts.reasoning)
            if regions:
                res.removed = [_reasoning_span(content, regions[0])]
                message["content"] = _cut(content, res.removed) or None
                if res.status == "unchanged":
                    res.status = "think-stripped"
        return res
    if isinstance(message.get("function_call"), dict):
        fc = message["function_call"]
        if isinstance(fc.get("arguments"), (dict, list)):
            fc["arguments"] = dumps(fc["arguments"])
            res.status = "normalised"
        res.calls = 1
        return res

    regions: list[Region] = []
    ex = Extraction()
    in_reasoning = False
    reasoning_field = None
    if content:
        ex, in_reasoning, regions = _search(content, ctx, opts.reasoning)
    visible = mask(content, [(a, b) for a, b, _, _ in regions]) if content else ""
    if not ex and not visible.strip():
        # vLLM's reasoning parser may move a tool call into the separate
        # reasoning field (vllm-project/vllm#39056): look there for tagged calls.
        for key in ("reasoning_content", "reasoning"):
            text = message.get(key)
            if isinstance(text, str) and text.strip():
                found = extract_tagged(text, ctx)
                if found:
                    ex, reasoning_field = found, key
                    break

    if truncated and not ex and not visible.strip():
        # A cut-off reply that is only reasoning (a leading block, or the
        # reasoning field) and holds call markup, even mid-sentence: it may
        # be a call that was cut short or an example, so it comes back
        # exactly as the server sent it (no stripping, no retry).
        texts = [content or ""] + [message.get(k) for k in ("reasoning_content", "reasoning")]
        fmt = next((f for t in texts if isinstance(t, str) and (f := call_markup(t))), None)
        if fmt:
            notes.append(
                f"reply was cut off (finish_reason: {finish}) inside reasoning with tool call markup; left as sent"
            )
            res.status = "unparsed"
            res.formats = [fmt]
            return res

    if ex.failures:
        for f in ex.failures:
            notes.append(f"{f.fmt}: {f.reason}")
        res.status = "unparsed"
        res.formats = sorted({f.fmt for f in ex.failures})
    elif ex.calls and truncated:
        # The reply was cut off (H1, review 4): the call may be an example at
        # the end of cut-off reasoning, or its arguments may be incomplete.
        # Never turn it into a call; keep finish_reason so the agent sees the
        # truncation.
        notes.append(f"reply was cut off (finish_reason: {finish}); tool call markup left as text")
        res.status = "unparsed"
        res.formats = ex.formats
    elif ex.calls:
        problems: list[str] = []
        tool_calls = []
        for call in ex.calls:
            args, issues = _finalise_args(call, tools, notes)
            for r in call.repairs:
                note = f"{call.name}: {r}"
                if note not in notes:
                    notes.append(note)
            problems.extend(f"{call.name}: {p}" for p in issues)
            tool_calls.append(_tool_call_obj(call.name, args, call.fmt))
        notes.extend(f"schema: {p}" for p in problems)
        if problems and opts.strict_schema:
            res.status = "unparsed"
            res.formats = ex.formats
            return res
        if api_style == "functions" and len(tool_calls) > 1:
            notes.append("several calls found but the legacy 'functions' API allows only one; left unchanged")
            res.status = "unparsed"
            res.formats = ex.formats
            return res
        # Minimal edit: the only change is deleting exact spans of the
        # original text (call markup with its joining whitespace and adjacent
        # end-of-turn tokens, and the leading reasoning block).
        res.call_spans = [(c.start, c.end) for c in ex.calls if c.end > c.start]
        spans: list[tuple[int, int]] = []
        if reasoning_field:
            field = message[reasoning_field]
            message[reasoning_field] = _cut(field, [removal_span(field, ex)]) or None
            res.call_spans = []
        elif in_reasoning:
            if not opts.strip_think:
                spans.append(removal_span(content, ex, limit=regions[-1][3]))
        else:
            spans.append(removal_span(content, ex))
        if opts.strip_think and content and regions:
            spans.append(_reasoning_span(content, regions[0]))
        res.removed = _merge(spans)
        message["content"] = (_cut(content, res.removed) if content else "") or None
        if api_style == "functions":
            message["function_call"] = tool_calls[0]["function"]
            choice["finish_reason"] = "function_call"
        else:
            message["tool_calls"] = tool_calls
            choice["finish_reason"] = "tool_calls"
        res.status = "repaired"
        res.calls = len(tool_calls)
        res.formats = [f + ("@reasoning" if (in_reasoning or reasoning_field) else "") for f in ex.formats]
        return res

    if content and opts.strip_think and regions:
        res.removed = [_reasoning_span(content, regions[0])]
        message["content"] = _cut(content, res.removed) or None
        if res.status == "unchanged":
            res.status = "think-stripped"
    final = message.get("content")
    if res.status != "unparsed" and not (isinstance(final, str) and final.strip()) and not visible.strip():
        res.empty = True
    return res


_PRIORITY = ["repaired", "unparsed", "normalised", "think-stripped", "unchanged"]


def _editable(response: dict[str, Any]) -> dict[str, Any]:
    """A copy of ``response`` that repairing may change, sharing everything else.

    Repairs only replace keys of the response, its choices, their messages
    and a message's ``function_call``, so only those are copied: no deep
    copy (which recursed once per nesting level of any field and failed on
    deeply nested replies, review 5 L1), and no copying of large strings.
    """
    new = dict(response)
    choices = new.get("choices")
    if isinstance(choices, list):
        copied = []
        for c in choices:
            if isinstance(c, dict):
                c = dict(c)
                if isinstance(c.get("message"), dict):
                    msg = c["message"] = dict(c["message"])
                    if isinstance(msg.get("function_call"), dict):
                        msg["function_call"] = dict(msg["function_call"])
            copied.append(c)
        new["choices"] = copied
    return new


def repair_response(request: Any, response: Any, opts: Options | None = None) -> Outcome:
    """Repair ``response`` (a ``chat.completion`` dict) for ``request``.

    Never raises: anything it does not understand is returned unchanged with
    ``status="skipped"``, and if repairing fails (``MemoryError``, or a bug)
    the response is returned untouched with ``status="unparsed"`` and
    ``Outcome.error`` set.
    """
    try:
        return _repair_response(request, response, opts or Options())
    except Exception as exc:
        name = type(exc).__name__
        return Outcome(
            response=response,
            status="unparsed",
            notes=[f"toolfix could not process this reply ({name}); left as the server sent it"],
            error=f"{name}: {exc}"[:500],
        )


def _repair_response(request: Any, response: Any, opts: Options) -> Outcome:
    if not isinstance(response, dict) or not is_tool_request(request):
        return Outcome(response=response, status="skipped")
    defs, api_style = tools_from_request(request)
    tools = ToolIndex(defs)
    new = _editable(response)
    choices = new.get("choices")
    if not isinstance(choices, list):
        return Outcome(response=response, status="skipped")
    notes: list[str] = []
    allow_whole = not _wants_json_output(request)
    indexed = [
        (i, _repair_choice(c, tools, api_style, opts, notes, allow_whole))
        for i, c in enumerate(choices)
        if isinstance(c, dict)
    ]
    results = [r for _, r in indexed]
    if not results:
        return Outcome(response=response, status="unchanged", empty=True)
    status = min((r.status for r in results), key=_PRIORITY.index)
    formats: list[str] = []
    for r in results:
        for f in r.formats:
            if f not in formats:
                formats.append(f)
    outcome = Outcome(
        response=new if status in {"repaired", "normalised", "think-stripped"} else response,
        status=status,
        formats=formats,
        calls=sum(r.calls for r in results),
        notes=notes,
        empty=all(r.empty for r in results),
    )
    if outcome.response is new:
        outcome.removed = {i: r.removed for i, r in indexed if r.removed}
        outcome.call_spans = {i: r.call_spans for i, r in indexed if r.call_spans}
    return outcome
