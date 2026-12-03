"""Find tool calls that a model wrote into ``message.content`` as text.

Pure functions, no I/O. Each extractor understands one model family's tool
call syntax. Sources for every format are cited next to its extractor; the
README repeats them. All positions are offsets into the original content, so
the caller can cut the parsed text out and keep any genuine prose.

Safety rules shared by every extractor:

* a call is only accepted if its name matches a tool defined in the request
  (exact, or case-insensitive with ``-``/``_`` treated alike);
* arguments must parse (with the conservative repairs in ``jsonrepair``) to a
  JSON object; nothing is ever invented;
* markup that looks like a tool call but cannot be parsed is reported as a
  failure, and the caller then leaves the whole response untouched;
* calls inside inline code spans are ignored, and calls inside a fenced code
  block are only accepted when the fence holds nothing but tool calls.
"""

from __future__ import annotations

import ast
import bisect
import json
import math
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .jsonrepair import JSONRepairError, loads, parse_prefix
from .schema import ToolIndex

__all__ = [
    "Call",
    "Context",
    "Extraction",
    "extract",
    "extract_tagged",
    "find_think_regions",
]

NAME_CHARS = r"[A-Za-z0-9_\-\.:]+"


@dataclass
class Call:
    fmt: str
    name: str  # canonical tool name from the request
    arguments: dict[str, Any]
    start: int
    end: int
    repairs: list[str] = field(default_factory=list)


@dataclass
class Failure:
    fmt: str
    start: int
    reason: str


@dataclass
class Extraction:
    calls: list[Call] = field(default_factory=list)
    failures: list[Failure] = field(default_factory=list)
    #: extra regions to delete from the content (e.g. wrapper tokens)
    extra_spans: list[tuple[int, int]] = field(default_factory=list)
    #: callables that clean leftover format tokens from the remaining prose
    cleanups: list[Callable[[str], str]] = field(default_factory=list)

    @property
    def formats(self) -> list[str]:
        seen: list[str] = []
        for c in self.calls:
            if c.fmt not in seen:
                seen.append(c.fmt)
        return seen

    def __bool__(self) -> bool:
        return bool(self.calls or self.failures)


@dataclass
class Context:
    tools: ToolIndex
    #: allow closing a JSON value whose final brackets are missing. Disabled
    #: when the upstream stopped because of max_tokens (``finish_reason:
    #: length``), where missing text may be more than a bracket.
    allow_truncated: bool = True


def _ast_parse(source: str) -> ast.Expression:
    # Model output may contain odd escapes; keep Python's SyntaxWarnings off stderr.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ast.parse(source, mode="eval")


def _literal(source: str) -> Any:
    """``ast.literal_eval`` without warnings: literals only, nothing is executed."""
    return ast.literal_eval(_ast_parse(source))


class _Bad(Exception):
    """Internal: a candidate looked like a tool call but could not be parsed."""


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def _parse_args(value: Any, ctx: Context, repairs: list[str]) -> dict[str, Any]:
    """Turn an emitted ``arguments`` value into a dict, or raise ``_Bad``."""
    if value is None:
        return {}
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        try:
            parsed, fixed = loads(text, allow_truncated=ctx.allow_truncated)
        except JSONRepairError as exc:
            raise _Bad(f"arguments are not valid JSON ({exc})") from None
        repairs.extend(fixed)
        repairs.append("arguments were a JSON string")
        value = parsed
    if not isinstance(value, dict):
        raise _Bad(f"arguments must be a JSON object, got {type(value).__name__}")
    return value


def _resolve(name: Any, ctx: Context) -> str:
    resolved = ctx.tools.resolve(name)
    if resolved is None:
        raise _Bad(f"tool {name!r} is not defined in the request")
    return resolved


_CALL_KEYS = {"name", "arguments", "parameters", "type", "id"}


def _call_from_obj(obj: Any, ctx: Context, repairs: list[str]) -> tuple[str, dict[str, Any]]:
    """Accept ``{"name", "arguments"|"parameters"}`` (optionally wrapped)."""
    if not isinstance(obj, dict):
        raise _Bad("tool call is not a JSON object")
    if "function" in obj and isinstance(obj["function"], dict) and "name" not in obj:
        obj = obj["function"]
    if "name" not in obj:
        raise _Bad("tool call has no 'name'")
    name = _resolve(obj["name"], ctx)
    args = obj["arguments"] if "arguments" in obj else obj.get("parameters")
    return name, _parse_args(args, ctx, repairs)


def _looks_like_call(obj: Any) -> bool:
    """Strict shape check used for bare/fenced JSON: name + args, nothing else."""
    if not isinstance(obj, dict):
        return False
    if "function" in obj and isinstance(obj["function"], dict) and set(obj) <= {"function", "type", "id"}:
        obj = obj["function"]
    if not isinstance(obj.get("name"), str):
        return False
    if not ({"arguments", "parameters"} & set(obj)):
        return False
    return set(obj) <= _CALL_KEYS


# ---------------------------------------------------------------------------
# code regions (fences and inline code) and think regions
# ---------------------------------------------------------------------------

_FENCE_LINE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})[ \t]*([^\s`]*)[^\n]*$", re.MULTILINE)


@dataclass
class Fence:
    start: int  # start of the opening fence line
    end: int  # end of the closing fence line (or end of text)
    inner_start: int
    inner_end: int
    lang: str


def find_fences(text: str, skip: list[tuple[int, int]] | None = None) -> list[Fence]:
    """Return fenced code blocks. Fence lines inside ``skip`` spans are ignored."""
    skip = sorted(skip or [])
    skip_starts = [a for a, _ in skip]
    fences: list[Fence] = []
    open_m: re.Match[str] | None = None
    for m in _FENCE_LINE.finditer(text):
        k = bisect.bisect_right(skip_starts, m.start()) - 1
        if k >= 0 and skip[k][0] <= m.start() < skip[k][1]:
            continue
        if open_m is None:
            open_m = m
        else:
            marker = open_m.group(1)
            closing = m.group(1)
            if closing[0] == marker[0] and len(closing) >= len(marker) and not m.group(2):
                inner_start = min(open_m.end() + 1, len(text))
                fences.append(Fence(open_m.start(), m.end(), inner_start, m.start(), open_m.group(2).lower()))
                open_m = None
    if open_m is not None:
        inner_start = min(open_m.end() + 1, len(text))
        fences.append(Fence(open_m.start(), len(text), inner_start, len(text), open_m.group(2).lower()))
    return fences


_BACKTICKS = re.compile(r"`+")


def inline_code_spans(text: str) -> list[tuple[int, int]]:
    """Return `code span` ranges, pairing backtick runs of equal length per line.

    Linear time: each run is paired with the next run of the same length on
    its line (CommonMark's rule); an unpaired run is literal text.
    """
    spans: list[tuple[int, int]] = []
    line_start = 0
    for line in text.split("\n"):
        if "`" in line and not _FENCE_LINE.match(line):
            runs = [(m.start(), m.end()) for m in _BACKTICKS.finditer(line)]
            nxt: list[int | None] = [None] * len(runs)
            last: dict[int, int] = {}
            for i in range(len(runs) - 1, -1, -1):
                length = runs[i][1] - runs[i][0]
                nxt[i] = last.get(length)
                last[length] = i
            i = 0
            while i < len(runs):
                j = nxt[i]
                if j is None:
                    i += 1
                    continue
                spans.append((line_start + runs[i][0], line_start + runs[j][1]))
                i = j + 1
        line_start += len(line) + 1
    return spans


def _inside(spans: list[tuple[int, int]], starts: list[int], pos: int) -> bool:
    k = bisect.bisect_right(starts, pos) - 1
    return k >= 0 and spans[k][0] < pos < spans[k][1]


_THINK_PAIR = re.compile(r"<think>.*?</think>", re.DOTALL)
_GEMMA_THOUGHT = re.compile(r"<\|channel>thought.*?(?:<channel\|>|$)", re.DOTALL)


def find_think_regions(text: str) -> list[tuple[int, int, int, int]]:
    """Return reasoning regions as ``(start, end, inner_start, inner_end)``.

    Handles ``<think>...</think>`` pairs (Qwen3, DeepSeek-R1, QwQ), a closing
    ``</think>`` with no opening tag (templates that put ``<think>`` in the
    prompt), an unclosed leading ``<think>``, and Gemma 4's
    ``<|channel>thought ... <channel|>`` block
    (https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4).
    """
    regions: list[tuple[int, int, int, int]] = []
    pairs = _THINK_PAIR.finditer(text) if "</think>" in text else ()
    for m in pairs:
        regions.append((m.start(), m.end(), m.start() + len("<think>"), m.end() - len("</think>")))
    covered = [(a, b) for a, b, _, _ in regions]

    def free(pos: int) -> bool:
        return not any(a <= pos < b for a, b in covered)

    # A stray </think> before any region: everything before it is reasoning.
    close = text.find("</think>")
    while close != -1 and not free(close):
        close = text.find("</think>", close + 1)
    if close != -1:
        first_open = text.find("<think>")
        no_open_before = first_open == -1 or first_open > close or not free(first_open)
        if no_open_before and all(a >= close for a, _ in covered):
            regions.append((0, close + len("</think>"), 0, close))
            covered.append((0, close + len("</think>")))
    # Unclosed leading <think>: the whole rest is reasoning.
    stripped = len(text) - len(text.lstrip())
    if text.startswith("<think>", stripped) and free(stripped):
        regions.append((stripped, len(text), stripped + len("<think>"), len(text)))
        covered.append((stripped, len(text)))
    for m in _GEMMA_THOUGHT.finditer(text):
        if free(m.start()):
            inner_end = m.end() - (len("<channel|>") if m.group(0).endswith("<channel|>") else 0)
            regions.append((m.start(), m.end(), m.start() + len("<|channel>thought"), inner_end))
            covered.append((m.start(), m.end()))
    regions.sort()
    return regions


def mask(text: str, spans: list[tuple[int, int]]) -> str:
    """Replace each span with spaces (newlines kept) so offsets stay valid."""
    if not spans:
        return text
    chars = list(text)
    for a, b in spans:
        for i in range(max(a, 0), min(b, len(chars))):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars)


# ---------------------------------------------------------------------------
# 1. DeepSeek V3 / R1 / V3.1 special tokens
# Format (vLLM deepseek_v3 / deepseek_v31 tool parsers,
# https://github.com/vllm-project/vllm/blob/main/vllm/tool_parsers/deepseekv3_tool_parser.py
# https://github.com/vllm-project/vllm/blob/main/vllm/tool_parsers/deepseekv31_tool_parser.py
# and the DeepSeek-V3.1 template,
# https://github.com/vllm-project/vllm/blob/v0.11.0/examples/tool_chat_template_deepseekv31.jinja ;
# model list: https://docs.vllm.ai/en/stable/features/tool_calling.html).
# Not confirmed against DeepSeek's own documentation.
#   V3/R1: <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>NAME
#          ```json\n{...}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>
#   V3.1:  <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>NAME<｜tool▁sep｜>{...}
#          <｜tool▁call▁end｜><｜tool▁calls▁end｜>
# The ASCII '|' and '_' spellings are accepted too, since some servers render
# the special tokens that way.
# ---------------------------------------------------------------------------


def _ds(word: str) -> str:
    return "<[｜|]" + "[▁_]".join(word.split()) + "[｜|]>"


_DS_CALL_BEGIN = re.compile(_ds("tool call begin"))
_DS_CALL_END = re.compile(_ds("tool call end"))
_DS_SEP = re.compile(_ds("tool sep"))
_DS_CALLS_BEGIN = re.compile(_ds("tool calls begin"))
_DS_CALLS_END = re.compile(_ds("tool calls end"))
_DS_LEFTOVER = re.compile(_ds("tool calls begin") + "|" + _ds("tool calls end") + "|" + _ds("end of sentence"))
_FENCED_BODY = re.compile(r"^\s*```[a-zA-Z_]*\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


def _unfence(body: str) -> str:
    m = _FENCED_BODY.match(body)
    return m.group(1) if m else body


def extract_deepseek(text: str, ctx: Context) -> Extraction:
    out = Extraction()
    begins = list(_DS_CALL_BEGIN.finditer(text))
    if not begins:
        return out
    for i, m in enumerate(begins):
        limit = begins[i + 1].start() if i + 1 < len(begins) else len(text)
        end_m = _DS_CALL_END.search(text, m.end(), limit)
        if end_m:
            body, end = text[m.end() : end_m.start()], end_m.end()
        else:
            calls_end = _DS_CALLS_END.search(text, m.end(), limit)
            stop = calls_end.start() if calls_end else limit
            body, end = text[m.end() : stop], stop
        repairs: list[str] = []
        try:
            sep = _DS_SEP.search(body)
            if not sep:
                raise _Bad("no <｜tool▁sep｜> in DeepSeek tool call")
            left, right = body[: sep.start()].strip(), body[sep.end() :]
            if left == "function" and "\n" in right.lstrip():
                # V3 / R1: type, then the name on its own line, then fenced JSON
                name_line, _, rest = right.lstrip().partition("\n")
                name, args_text = name_line.strip(), _unfence(rest)
            else:
                name, args_text = left, _unfence(right)
            resolved = _resolve(name, ctx)
            args = _parse_args(args_text, ctx, repairs)
            repairs = [r for r in repairs if r != "arguments were a JSON string"]
            out.calls.append(Call("deepseek", resolved, args, m.start(), end, repairs))
        except _Bad as exc:
            out.failures.append(Failure("deepseek", m.start(), str(exc)))
    out.cleanups.append(lambda s: _DS_LEFTOVER.sub("", s))
    return out


# ---------------------------------------------------------------------------
# 2. gpt-oss "harmony" leakage
# Format (OpenAI harmony guide,
# https://developers.openai.com/cookbook/articles/openai-harmony):
#   <|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"location":"SF"}<|call|>
# The recipient may also sit in the role part of the header:
#   <|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>{...}<|call|>
# ---------------------------------------------------------------------------

_HARMONY_TO = re.compile(r"to=functions\.(" + NAME_CHARS + r")")
_HARMONY_HEADER_TOKENS = ("<|start|>", "<|channel|>")
_HARMONY_STOPS = ("<|message|>", "<|end|>", "<|call|>", "<|return|>")
_HARMONY_ANALYSIS = re.compile(
    r"(?:<\|start\|>assistant)?<\|channel\|>analysis<\|message\|>.*?(?:<\|end\|>|(?=<\|start\|>)|$)", re.DOTALL
)
_HARMONY_HEADER = re.compile(r"(?:<\|start\|>assistant)?<\|channel\|>(?:final|commentary)<\|message\|>")
_HARMONY_TOKEN = re.compile(r"<\|(?:start|end|return|call|channel|message|constrain)\|>(?:assistant)?")


def _harmony_cleanup(text: str) -> str:
    text = _HARMONY_ANALYSIS.sub("", text)
    text = _HARMONY_HEADER.sub("", text)
    return _HARMONY_TOKEN.sub("", text)


def extract_harmony(text: str, ctx: Context) -> Extraction:
    out = Extraction()
    for m in _HARMONY_TO.finditer(text):
        # Walk back to the start of this message header.
        start = m.start()
        # A header is short: only look a bounded distance back and forward.
        window = max(0, m.start() - 256)
        header_floor = max(text.rfind(tok, window, m.start()) for tok in _HARMONY_STOPS)
        for tok in _HARMONY_HEADER_TOKENS:
            pos = text.rfind(tok, max(window, header_floor + 1), m.start())
            while pos != -1:
                start = min(start, pos)
                pos = text.rfind(tok, max(window, header_floor + 1), pos)
        msg = text.find("<|message|>", m.end(), m.end() + 200 + len("<|message|>"))
        if msg == -1 or "<|start|>" in text[m.end() : msg] or "<|end|>" in text[m.end() : msg]:
            continue  # not a complete header: not confident it is a call
        name = m.group(1).rstrip(".:")
        repairs: list[str] = []
        try:
            resolved = _resolve(name, ctx)
            try:
                value, end, fixed = parse_prefix(text, msg + len("<|message|>"), allow_truncated=ctx.allow_truncated)
            except JSONRepairError as exc:
                raise _Bad(f"arguments are not valid JSON ({exc})") from None
            repairs.extend(fixed)
            args = _parse_args(value, ctx, repairs)
            rest = text[end:]
            stripped = rest.lstrip()
            for tok in ("<|call|>", "<|end|>"):
                if stripped.startswith(tok):
                    end += len(rest) - len(stripped) + len(tok)
                    break
            out.calls.append(Call("harmony", resolved, args, start, end, repairs))
        except _Bad as exc:
            out.failures.append(Failure("harmony", start, str(exc)))
    if out:
        out.cleanups.append(_harmony_cleanup)
    return out


# ---------------------------------------------------------------------------
# 3. Gemma 4 and FunctionGemma
# Gemma 4 (https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4):
#   <|tool_call>call:get_current_temperature{location:<|"|>London<|"|>}<tool_call|>
# FunctionGemma (https://docs.vllm.ai/en/stable/features/tool_calling.html):
#   <start_function_call>call:get_weather{location:<escape>London<escape>}<end_function_call>
# Strings are delimited by <|"|> (or <escape>); keys are unquoted. Numbers are
# documented; booleans, arrays and nested objects are not, so they are parsed
# with the same lenient JSON reader (unconfirmed, see README Limits).
# ---------------------------------------------------------------------------

_GEMMA_START = re.compile(r"<\|tool_call>|<start_function_call>")
_GEMMA_END = re.compile(r"<tool_call\|>|<end_function_call>")
_GEMMA_HEAD = re.compile(r"\s*call:\s*(" + NAME_CHARS + r")\s*")
_GEMMA_STRING = re.compile(r"<\|\"\|>(.*?)<\|\"\|>|<escape>(.*?)<escape>", re.DOTALL)


def _gemma_to_json(body: str) -> str:
    return _GEMMA_STRING.sub(lambda m: json.dumps(m.group(1) if m.group(1) is not None else m.group(2)), body)


def extract_gemma(text: str, ctx: Context) -> Extraction:
    out = Extraction()
    starts = list(_GEMMA_START.finditer(text))
    for i, m in enumerate(starts):
        limit = starts[i + 1].start() if i + 1 < len(starts) else len(text)
        end_m = _GEMMA_END.search(text, m.end(), limit)
        body_end = end_m.start() if end_m else limit
        end = end_m.end() if end_m else limit
        repairs: list[str] = []
        try:
            head = _GEMMA_HEAD.match(text, m.end(), body_end)
            if not head:
                raise _Bad("expected 'call:NAME{...}' after the tool call token")
            resolved = _resolve(head.group(1), ctx)
            body = text[head.end() : body_end].strip()
            if (body.count('<|"|>') % 2) or (body.count("<escape>") % 2):
                raise _Bad("unbalanced string delimiter in Gemma tool call")
            if not body:
                args: dict[str, Any] = {}
            else:
                try:
                    value, fixed = loads(_gemma_to_json(body), allow_truncated=ctx.allow_truncated)
                except JSONRepairError as exc:
                    raise _Bad(f"arguments are not valid ({exc})") from None
                repairs.extend(r for r in fixed if r != "unquoted key")
                args = _parse_args(value, ctx, repairs)
            out.calls.append(Call("gemma", resolved, args, m.start(), end, repairs))
        except _Bad as exc:
            out.failures.append(Failure("gemma", m.start(), str(exc)))
    return out


# ---------------------------------------------------------------------------
# 4. Mistral [TOOL_CALLS]
# Formats (mistral-common instruct tokenizers,
# https://github.com/mistralai/mistral-common/blob/main/src/mistral_common/tokens/tokenizers/instruct.py
# and the vLLM mistral tool parser docs,
# https://docs.vllm.ai/en/stable/features/tool_calling.html):
#   tokenizer < v11: [TOOL_CALLS][{"name": "f", "arguments": {...}}, ...]
#   tokenizer v11:   [TOOL_CALLS]f[CALL_ID]abc123def[ARGS]{...}
#   tokenizer v13+:  [TOOL_CALLS]f[ARGS]{...}   (repeated per call)
# ---------------------------------------------------------------------------

_MISTRAL_TOKEN = "[TOOL_CALLS]"
_MISTRAL_NAMED = re.compile(r"\s*(" + NAME_CHARS + r")\s*(?:\[CALL_ID\]\s*[A-Za-z0-9_\-]*\s*)?(\[ARGS\])?\s*")


def extract_mistral(text: str, ctx: Context) -> Extraction:
    out = Extraction()
    pos = text.find(_MISTRAL_TOKEN)
    while pos != -1:
        body_start = pos + len(_MISTRAL_TOKEN)
        repairs: list[str] = []
        next_pos = text.find(_MISTRAL_TOKEN, body_start)
        try:
            j = body_start
            while j < len(text) and text[j] in " \t\r\n":
                j += 1
            if j < len(text) and text[j] == "[" and not text.startswith("[ARGS]", j):
                try:
                    value, end, fixed = parse_prefix(text, j, allow_truncated=ctx.allow_truncated)
                except JSONRepairError as exc:
                    raise _Bad(f"tool call list is not valid JSON ({exc})") from None
                repairs.extend(fixed)
                if not isinstance(value, list) or not value:
                    raise _Bad("expected a non-empty list after [TOOL_CALLS]")
                parsed = [_call_from_obj(obj, ctx, repairs) for obj in value]
                for k, (name, args) in enumerate(parsed):
                    out.calls.append(Call("mistral", name, args, pos if k == 0 else end, end, list(repairs)))
            else:
                head = _MISTRAL_NAMED.match(text, body_start)
                brace = head is not None and head.end() < len(text) and text[head.end()] == "{"
                if not head or not (brace or head.group(2)):
                    # e.g. prose that mentions the marker: not a call, not a failure
                    pos = next_pos
                    continue
                if not brace:
                    raise _Bad("expected NAME[ARGS]{...} after [TOOL_CALLS]")
                resolved = _resolve(head.group(1), ctx)
                try:
                    value, end, fixed = parse_prefix(text, head.end(), allow_truncated=ctx.allow_truncated)
                except JSONRepairError as exc:
                    raise _Bad(f"arguments are not valid JSON ({exc})") from None
                repairs.extend(fixed)
                args = _parse_args(value, ctx, repairs)
                out.calls.append(Call("mistral", resolved, args, pos, end, repairs))
            if next_pos != -1 and next_pos < end:
                next_pos = text.find(_MISTRAL_TOKEN, end)
        except _Bad as exc:
            out.failures.append(Failure("mistral", pos, str(exc)))
        pos = next_pos
    if out:
        out.cleanups.append(lambda s: s.replace("</s>", ""))
    return out


# ---------------------------------------------------------------------------
# 5. <tool_call> tags: Hermes JSON and Qwen3-Coder XML
# Hermes / Qwen2.5 / Qwen3 / QwQ (vLLM hermes parser,
# https://github.com/vllm-project/vllm/blob/main/vllm/tool_parsers/hermes_tool_parser.py
# and https://github.com/vllm-project/vllm/blob/v0.11.0/examples/tool_chat_template_hermes.jinja ;
# Qwen recommends Hermes-style tool use,
# https://qwen.readthedocs.io/en/latest/framework/function_call.html):
#   <tool_call>\n{"name": "f", "arguments": {...}}\n</tool_call>
# Qwen3-Coder / Qwen3.5 XML (vLLM qwen3_xml / qwen3_coder parser,
# https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/entrypoints/openai/tool_parsers/qwen3coder_tool_parser.py
# model list: https://docs.vllm.ai/en/stable/features/tool_calling.html):
#   <tool_call>\n<function=f>\n<parameter=path>\nsrc/a.py\n</parameter>\n</function>\n</tool_call>
# Parameter values are raw text; like vLLM, one leading and one trailing
# newline is removed and the value is converted using the tool's JSON schema.
# Qwen3-Coder sometimes drops the opening <tool_call> (QwenLM/Qwen3-Coder#475),
# so a bare <function=...>...</function> is accepted when the name matches.
# ---------------------------------------------------------------------------

_TC_OPEN = "<tool_call>"
_TC_CLOSE = "</tool_call>"
_XML_FUNC = re.compile(r"<function=([^>\n]+)>(.*?)(</function>|(?=<function=)|$)", re.DOTALL)
_XML_PARAM = re.compile(r"<parameter=([^>\n]+)>(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>)|$)", re.DOTALL)
_BARE_FUNC = re.compile(r"<function=([^>\n]+)>(.*?)</function>(\s*</tool_call>)?", re.DOTALL)


def _xml_value(raw: str, prop: Any, repairs: list[str]) -> Any:
    if raw.startswith("\n"):
        raw = raw[1:]
    if raw.endswith("\n"):
        raw = raw[:-1]
    t = prop.get("type") if isinstance(prop, dict) else None
    types = [t] if isinstance(t, str) else [x for x in t if isinstance(x, str)] if isinstance(t, list) else []
    if not types or "string" in types:
        return raw
    s = raw.strip()
    if s.lower() == "null" and ("null" in types or len(types) == 1):
        return None
    for ty in types:
        if ty == "integer" and re.fullmatch(r"[+-]?\d+", s):
            return int(s)
        if ty == "number":
            try:
                f = float(s)
            except ValueError:
                continue
            if not math.isfinite(f):
                continue
            return int(f) if f.is_integer() and re.fullmatch(r"[+-]?\d+(\.0*)?", s) else f
        if ty == "boolean" and s.lower() in {"true", "false"}:
            return s.lower() == "true"
        if ty in {"object", "array"}:
            try:
                value, fixed = loads(s, allow_truncated=False)
            except JSONRepairError:
                try:
                    value = _literal(s)
                    fixed = ["python literal value"]
                except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                    continue
            if (ty == "object" and isinstance(value, dict)) or (ty == "array" and isinstance(value, list)):
                repairs.extend(fixed)
                return value
    return raw  # leave as text; schema validation reports the mismatch


def _parse_xml_function(
    name_raw: str, body: str, closed: bool, ctx: Context, repairs: list[str]
) -> tuple[str, dict[str, Any]]:
    resolved = _resolve(name_raw.strip(), ctx)
    if not closed and not ctx.allow_truncated:
        raise _Bad("tool call was cut off (no </function>)")
    props = ctx.tools.schema(resolved).get("properties")
    props = props if isinstance(props, dict) else {}
    args: dict[str, Any] = {}
    leftover = _XML_PARAM.sub("", body).strip()
    if leftover:
        raise _Bad(f"unexpected text inside <function=...>: {leftover[:40]!r}")
    for pm in _XML_PARAM.finditer(body):
        key = pm.group(1).strip()
        args[key] = _xml_value(pm.group(2), props.get(key), repairs)
    return resolved, args


def _parse_json_sequence(
    body: str, ctx: Context, repairs: list[str], *, stop_at_text: bool = False, start: int = 0
) -> tuple[list[tuple[str, dict[str, Any]]], int]:
    """Parse one or more JSON call objects. Returns ``(calls, end_offset)``.

    With ``stop_at_text`` parsing starts at ``start`` and ends at the first
    character that cannot start another JSON value (used for
    ``<|python_tag|>`` followed by prose); the offset returned is absolute.
    """
    if not stop_at_text:
        body = _unfence(body.strip())
    calls: list[tuple[str, dict[str, Any]]] = []
    i = start
    end = start
    while True:
        while i < len(body) and body[i] in " \t\r\n,;":
            i += 1
        if i >= len(body):
            break
        if stop_at_text and body[i] not in "{[":
            break
        try:
            value, i, fixed = parse_prefix(body, i, allow_truncated=ctx.allow_truncated)
        except JSONRepairError as exc:
            raise _Bad(f"tool call is not valid JSON ({exc})") from None
        repairs.extend(fixed)
        end = i
        items = value if isinstance(value, list) else [value]
        for obj in items:
            calls.append(_call_from_obj(obj, ctx, repairs))
    if not calls:
        raise _Bad("no tool call found in block")
    return calls, end


def extract_tool_call_tags(text: str, ctx: Context) -> Extraction:
    out = Extraction()
    consumed: list[tuple[int, int]] = []
    opens = [m.start() for m in re.finditer(re.escape(_TC_OPEN), text)]
    closes = [m.start() for m in re.finditer(re.escape(_TC_CLOSE), text)]

    def next_at(positions: list[int], at: int) -> int:
        k = bisect.bisect_left(positions, at)
        return positions[k] if k < len(positions) else -1

    pos = opens[0] if opens else -1
    while pos != -1:
        body_start = pos + len(_TC_OPEN)
        close = next_at(closes, body_start)
        nxt = next_at(opens, body_start)
        closed_tag = close != -1 and (nxt == -1 or close < nxt)
        if closed_tag:
            body, end = text[body_start:close], close + len(_TC_CLOSE)
        else:
            body, end = text[body_start : nxt if nxt != -1 else len(text)], nxt if nxt != -1 else len(text)
        repairs: list[str] = []
        lead = body.lstrip()
        try:
            if lead.startswith("<function="):
                found = list(_XML_FUNC.finditer(body))
                outside = _XML_FUNC.sub("", body).strip()
                if outside:
                    raise _Bad(f"unexpected text inside <tool_call>: {outside[:40]!r}")
                parsed = [
                    _parse_xml_function(f.group(1), f.group(2), bool(f.group(3)) or closed_tag, ctx, repairs)
                    for f in found
                ]
                fmt = "qwen3_coder_xml"
            elif lead[:1] in ("{", "[", "`"):
                fmt = "hermes"
                try:
                    if not closed_tag and not ctx.allow_truncated:
                        raise _Bad("tool call was cut off (no </tool_call>)")
                    parsed, _ = _parse_json_sequence(body, ctx, repairs)
                except _Bad as first:
                    # An argument string may itself contain "</tool_call>" (for
                    # example a file being written). Parse the JSON from the
                    # opening tag and accept it if a closing tag follows.
                    retry: list[str] = []
                    try:
                        parsed, after = _parse_json_sequence(text, ctx, retry, stop_at_text=True, start=body_start)
                    except _Bad:
                        raise first from None
                    k = after
                    while k < len(text) and text[k] in " \t\r\n":
                        k += 1
                    if text.startswith(_TC_CLOSE, k):
                        end = k + len(_TC_CLOSE)
                    elif not closed_tag and parsed:
                        # <tool_call>{complete call} followed by prose and no
                        # closing tag: the prose stays as content.
                        end = after
                        retry.append("missing </tool_call>")
                    else:
                        raise first from None
                    repairs = retry
            else:
                # Prose that mentions the tag ("wrap calls in <tool_call> tags"):
                # not a call and not a failure.
                pos = nxt
                continue
            for k, (name, args) in enumerate(parsed):
                out.calls.append(Call(fmt, name, args, pos if k == 0 else end, end, list(repairs)))
        except _Bad as exc:
            out.failures.append(Failure("tool_call_tag", pos, str(exc)))
        consumed.append((pos, end))
        pos = next_at(opens, max(end, body_start))
    # Bare <function=...> blocks outside any <tool_call> (missing opening tag).
    bare = _BARE_FUNC.finditer(text) if "</function>" in text else ()
    for m in bare:
        if any(a <= m.start() < b for a, b in consumed):
            continue
        if ctx.tools.resolve(m.group(1).strip()) is None:
            continue  # weak evidence without the wrapper: ignore, do not flag
        repairs = ["missing <tool_call> wrapper"]
        try:
            name, args = _parse_xml_function(m.group(1), m.group(2), True, ctx, repairs)
            out.calls.append(Call("qwen3_coder_xml", name, args, m.start(), m.end(), repairs))
        except _Bad as exc:
            out.failures.append(Failure("qwen3_coder_xml", m.start(), str(exc)))
    out.calls.sort(key=lambda c: c.start)
    return out


# ---------------------------------------------------------------------------
# 6. Llama <|python_tag|> prefix with JSON
# Llama 3.1 prompt format
# (https://dev.meta.ai/llama/docs/model-cards-and-prompt-formats/llama3_1):
# custom tools answer {"name": "f", "parameters": {...}}; <|python_tag|> marks
# a tool call. Llama 3.x may separate several calls with ';' (vLLM llama3_json,
# https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/entrypoints/openai/tool_parsers/llama_tool_parser.py).
# Built-in tool calls such as brave_search.call(...) are not JSON and are left
# alone.
# ---------------------------------------------------------------------------

_PY_TAG = "<|python_tag|>"
_LLAMA_LEFTOVER = re.compile(r"<\|(?:eom_id|eot_id|python_tag)\|>")


def extract_python_tag(text: str, ctx: Context) -> Extraction:
    out = Extraction()
    pos = text.find(_PY_TAG)
    while pos != -1:
        j = pos + len(_PY_TAG)
        while j < len(text) and text[j] in " \t\r\n":
            j += 1
        nxt = text.find(_PY_TAG, j)
        if j < len(text) and text[j] in "{[":
            repairs: list[str] = []
            try:
                stop = nxt if nxt != -1 else len(text)
                segment = _LLAMA_LEFTOVER.sub(lambda m: " " * len(m.group(0)), text[j:stop])
                parsed, used = _parse_json_sequence(segment, ctx, repairs, stop_at_text=True)
                end = j + used
                for k, (name, args) in enumerate(parsed):
                    out.calls.append(Call("llama_json", name, args, pos if k == 0 else end, end, list(repairs)))
            except _Bad as exc:
                out.failures.append(Failure("llama_json", pos, str(exc)))
        pos = nxt
    if out:
        out.cleanups.append(lambda s: _LLAMA_LEFTOVER.sub("", s))
    return out


# ---------------------------------------------------------------------------
# 7. Fenced JSON: ```json {"name": ..., "arguments": ...} ``` and ```tool_call
# Not a model's official format; a common fallback when a model is prompted
# with tools but has no native tool tokens. Rules to avoid false positives:
# ```tool_call / ```tool / ```function_call fences are always tool calls;
# ```json (or unlabelled) fences only count when every fence in the reply is a
# tool call and nothing but whitespace follows the last one.
# ---------------------------------------------------------------------------

_TOOL_FENCE_LANGS = {"tool_call", "tool_calls", "tool", "function_call", "tool_code"}
_JSON_FENCE_LANGS = {"json", "jsonc", "json5", ""}


def extract_fenced(text: str, ctx: Context) -> Extraction:
    out = Extraction()
    fences = find_fences(text)
    candidates: list[tuple[Fence, list[tuple[str, dict[str, Any]]], list[str]]] = []
    any_plain_json_call = False
    for f in fences:
        if f.lang not in _TOOL_FENCE_LANGS and f.lang not in _JSON_FENCE_LANGS:
            continue
        inner = text[f.inner_start : f.inner_end]
        repairs: list[str] = []
        if f.lang in _TOOL_FENCE_LANGS:
            try:
                parsed, _ = _parse_json_sequence(inner, ctx, repairs)
                candidates.append((f, parsed, repairs))
            except _Bad as exc:
                out.failures.append(Failure("fenced_json", f.start, str(exc)))
            continue
        try:
            value, fixed = loads(inner.strip(), allow_truncated=False)
        except JSONRepairError:
            continue
        items = value if isinstance(value, list) else [value]
        if not items or not all(_looks_like_call(o) for o in items):
            continue
        try:
            parsed = [_call_from_obj(o, ctx, repairs) for o in items]
        except _Bad as exc:
            out.failures.append(Failure("fenced_json", f.start, str(exc)))
            continue
        repairs.extend(fixed)
        candidates.append((f, parsed, repairs))
        any_plain_json_call = True
    if any_plain_json_call:
        accepted = {id(f) for f, _, _ in candidates}
        all_fences_are_calls = all(id(f) in accepted for f in fences)
        last_end = max(f.end for f, _, _ in candidates)
        if not all_fences_are_calls or text[last_end:].strip():
            # Looks like an example in an explanation; keep only explicit
            # ```tool_call fences.
            candidates = [c for c in candidates if c[0].lang in _TOOL_FENCE_LANGS]
            out.failures = [
                x for x in out.failures if any(f.start == x.start and f.lang in _TOOL_FENCE_LANGS for f in fences)
            ]
    for f, parsed, repairs in candidates:
        for k, (name, args) in enumerate(parsed):
            out.calls.append(Call("fenced_json", name, args, f.start if k == 0 else f.end, f.end, list(repairs)))
    return out


# ---------------------------------------------------------------------------
# 8. Bare JSON (Llama 3.1/3.2/4 JSON tool calling, and many other models)
# {"name": "f", "parameters": {...}} per the Llama 3.1 prompt format page
# (https://dev.meta.ai/llama/docs/model-cards-and-prompt-formats/llama3_1);
# "arguments" is accepted as well. Only accepted when the whole reply (after
# reasoning, whitespace, a single code fence and Llama end tokens are removed)
# is one such object, a list of them, or several separated by ';'.
# ---------------------------------------------------------------------------

_WHOLE_FENCE = re.compile(r"^```[A-Za-z_]*[ \t]*\n(.*?)\n?```$", re.DOTALL)
_TRAILING_TOKENS = re.compile(r"(?:\s*(?:<\|eom_id\|>|<\|eot_id\|>|</tool_call>|<\|python_end\|>))+\s*$")
_LEADING_TOKENS = re.compile(r"^\s*(?:<\|python_tag\|>|<\|python_start\|>|<tool_call>)\s*")


def _whole_payload(text: str) -> tuple[int, int, str] | None:
    """Return ``(start, end, payload)`` for the non-blank body of ``text``."""
    stripped = text.strip()
    if not stripped:
        return None
    start = text.find(stripped)
    end = start + len(stripped)
    body = stripped
    lead = _LEADING_TOKENS.match(body)
    if lead:
        body = body[lead.end() :]
    trail = _TRAILING_TOKENS.search(body)
    if trail:
        body = body[: trail.start()]
    m = _WHOLE_FENCE.match(body.strip())
    if m:
        body = m.group(1)
    return start, end, body.strip()


def extract_bare_json(text: str, ctx: Context) -> Extraction:
    out = Extraction()
    whole = _whole_payload(text)
    if not whole:
        return out
    start, end, body = whole
    if body[:1] not in "{[":
        return out
    try:
        value, fixed = loads(body, allow_truncated=ctx.allow_truncated)
        items = value if isinstance(value, list) else [value]
    except JSONRepairError:
        # Llama 3.x can emit several objects separated by ';'
        items, fixed = [], []
        i = 0
        try:
            while i < len(body):
                v, i, f = parse_prefix(body, i, allow_truncated=False)
                items.append(v)
                fixed.extend(f)
                while i < len(body) and body[i] in " \t\r\n;":
                    i += 1
        except JSONRepairError:
            return out
    if not items or not all(_looks_like_call(o) for o in items):
        return out
    repairs = list(fixed)
    try:
        parsed = [_call_from_obj(o, ctx, repairs) for o in items]
    except _Bad as exc:
        out.failures.append(Failure("bare_json", start, str(exc)))
        return out
    for k, (name, args) in enumerate(parsed):
        out.calls.append(Call("bare_json", name, args, start if k == 0 else end, end, list(repairs)))
    return out


# ---------------------------------------------------------------------------
# 9. Pythonic list: [get_weather(city='San Francisco', metric='celsius')]
# Llama 3.2 1B/3B, Llama 4 and ToolACE (vLLM "pythonic" parser,
# https://docs.vllm.ai/en/stable/features/tool_calling.html). Only accepted
# when the whole reply is such a list, every call uses keyword arguments with
# literal values, and every name matches a tool. Parsed with ast, never eval.
# ---------------------------------------------------------------------------


def extract_pythonic(text: str, ctx: Context) -> Extraction:
    out = Extraction()
    whole = _whole_payload(text)
    if not whole:
        return out
    start, end, body = whole
    if not (body.startswith("[") and body.endswith("]") and "(" in body):
        return out
    try:
        tree = _ast_parse(body)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return out
    node = tree.body
    if not isinstance(node, ast.List) or not node.elts:
        return out
    parsed: list[tuple[str, dict[str, Any]]] = []
    for call in node.elts:
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.args:
            return out
        name = ctx.tools.resolve(call.func.id)
        if name is None:
            return out  # a Python list of calls to unknown functions: leave it
        args: dict[str, Any] = {}
        for kw in call.keywords:
            if kw.arg is None:
                return out
            try:
                args[kw.arg] = ast.literal_eval(kw.value)
            except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                return out
        parsed.append((name, args))
    for k, (name, args) in enumerate(parsed):
        out.calls.append(Call("pythonic", name, args, start if k == 0 else end, end, []))
    return out


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

#: Extractors that look for explicit markers anywhere in the text.
TAGGED = (
    extract_deepseek,
    extract_harmony,
    extract_gemma,
    extract_mistral,
    extract_tool_call_tags,
    extract_python_tag,
)
#: Extractors that only fire when the whole reply is a tool call.
WHOLE = (extract_fenced, extract_bare_json, extract_pythonic)


def _filter_code(text: str, ex: Extraction) -> Extraction:
    """Drop calls/failures inside inline code or inside mixed code fences."""
    call_spans = [(c.start, c.end) for c in ex.calls]
    fences = find_fences(text, skip=call_spans)
    fence_starts = [f.inner_start for f in fences]
    # Backticks inside a call's own text must not open or close a code span.
    code_spans = inline_code_spans(mask(text, call_spans))
    code_starts = [a for a, _ in code_spans]
    kept = Extraction(extra_spans=list(ex.extra_spans), cleanups=list(ex.cleanups))

    def fence_of(pos: int) -> Fence | None:
        k = bisect.bisect_right(fence_starts, pos) - 1
        if k >= 0 and fences[k].inner_start <= pos < fences[k].inner_end:
            return fences[k]
        return None

    by_fence: dict[int, list[Call]] = {}
    for c in ex.calls:
        if _inside(code_spans, code_starts, c.start):
            continue
        f = fence_of(c.start)
        if f is None:
            kept.calls.append(c)
        else:
            by_fence.setdefault(f.start, []).append(c)
    for f in fences:
        calls = by_fence.get(f.start)
        if not calls:
            continue
        inner = mask(
            text[f.inner_start : f.inner_end], [(c.start - f.inner_start, c.end - f.inner_start) for c in calls]
        )
        if not inner.strip():
            kept.calls.extend(calls)
            kept.extra_spans.append((f.start, f.end))
    for fl in ex.failures:
        if _inside(code_spans, code_starts, fl.start) or fence_of(fl.start) is not None:
            continue
        kept.failures.append(fl)
    kept.calls.sort(key=lambda c: c.start)
    return kept


def extract_tagged(text: str, ctx: Context) -> Extraction:
    """Run the marker-based extractors; the first one that finds anything wins."""
    for fn in TAGGED:
        ex = fn(text, ctx)
        if ex:
            ex = _filter_code(text, ex)
            if ex:
                return ex
    return Extraction()


def extract(text: str, ctx: Context) -> Extraction:
    """Find tool calls in ``text``. See the module docstring for the rules."""
    if not text or not ctx.tools:
        return Extraction()
    ex = extract_tagged(text, ctx)
    if ex:
        return ex
    for fn in WHOLE:
        ex = fn(text, ctx)
        if ex:
            return ex
    return Extraction()
