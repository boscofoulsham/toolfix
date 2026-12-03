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
* calls inside inline code spans or fenced code blocks are ignored (a fenced
  JSON block counts only when it is the entire reply);
* marker-based calls must start the reply, a line or follow a sentence end,
  and only whitespace or end-of-turn tokens may follow them, so markup quoted
  in an explanation is left alone.
"""

from __future__ import annotations

import ast
import bisect
import itertools
import json
import math
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .jsonrepair import JSONRepairError, loads, parse_prefix, strict_prefix
from .jsontext import number_from_text
from .schema import ToolIndex

__all__ = [
    "Call",
    "Context",
    "Extraction",
    "call_markup",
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
    #: length``), where missing text may be more than a bracket. Even when
    #: allowed, a bracket is only closed inside a call whose format's own
    #: closing marker is present (``</tool_call>``, ``<tool_call|>``,
    #: ``<｜tool▁call▁end｜>``, a closing fence): a call that simply stops
    #: is never completed.
    allow_truncated: bool = True
    #: allow the whole-reply formats (bare JSON, a lone fenced JSON block,
    #: pythonic lists). Off when the request asked for JSON output
    #: (``response_format``), where a JSON reply is the expected answer.
    allow_whole: bool = True


def _ast_parse(source: str) -> ast.Expression:
    # Model output may contain odd escapes; keep Python's SyntaxWarnings off stderr.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ast.parse(source, mode="eval")


def _literal(source: str) -> Any:
    """A Python literal with a JSON equivalent (see :func:`_py_json_value`)."""
    return _py_json_value(_ast_parse(source).body, source)


def _py_number(node: ast.AST, value: int | float, source: str) -> int | float:
    # Keep the number's text when it is written as a JSON number (1.50 stays
    # 1.50); Python-only spellings (1_000, 0x10, .5) become the plain number.
    text = ast.get_source_segment(source, node)
    exact = number_from_text(text) if text else None
    if exact is not None:
        return exact
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("number is out of range")
    str(value)  # ValueError past Python's digit limit
    return value


def _py_json_value(node: ast.AST, source: str) -> Any:
    """Evaluate a Python literal that has a JSON equivalent, without executing anything.

    Strings, numbers, ``True``/``False``/``None``, lists, tuples and dicts
    with string keys. Anything else (sets, bytes, complex numbers, ``...``,
    names, calls) raises ``ValueError``: it cannot be a JSON argument.
    """
    if isinstance(node, ast.Constant):
        value = node.value
        if value is None or isinstance(value, (bool, str)):
            return value
        if type(value) in (int, float):
            return _py_number(node, value, source)
        raise ValueError(f"{type(value).__name__} is not a JSON value")
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) in (int, float)
    ):
        operand = node.operand.value
        return _py_number(node, -operand if isinstance(node.op, ast.USub) else operand, source)
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_py_json_value(e, source) for e in node.elts]
    if isinstance(node, ast.Dict):
        out: dict[str, Any] = {}
        for k, v in zip(node.keys, node.values, strict=True):
            key = None if k is None else _py_json_value(k, source)
            if not isinstance(key, str):
                raise ValueError("dict keys must be strings")
            out[key] = _py_json_value(v, source)
        return out
    raise ValueError(f"{type(node).__name__} is not a literal")


class _Bad(Exception):
    """Internal: a candidate looked like a tool call but could not be parsed."""


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def _parse_args(value: Any, ctx: Context, repairs: list[str], *, allow_truncated: bool | None = None) -> dict[str, Any]:
    """Turn an emitted ``arguments`` value into a dict, or raise ``_Bad``.

    ``None`` or an empty string gives ``{}``; callers only pass those when the
    format closed the call (``{"name": "f"}``, ``NAME<｜tool▁sep｜><｜tool▁call▁end｜>``),
    so an empty argument list is what the model wrote, never a guess.
    """
    if value is None:
        return {}
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        try:
            parsed, fixed = loads(
                text, allow_truncated=ctx.allow_truncated if allow_truncated is None else allow_truncated
            )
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
    parsed = _parse_args(args, ctx, repairs)
    if _schema_like(parsed) and not _tool_takes_schema_keys(name, ctx):
        raise _Bad("arguments look like a JSON Schema (a tool definition), not a call")
    return name, parsed


def _schema_like(args: Any) -> bool:
    """True for ``{"type": "object", "properties"/"required": ...}``: a tool definition's parameters."""
    return isinstance(args, dict) and args.get("type") == "object" and bool({"properties", "required"} & set(args))


def _tool_takes_schema_keys(name: str, ctx: Context) -> bool:
    props = ctx.tools.schema(name).get("properties")
    return isinstance(props, dict) and bool({"type", "properties", "required"} & set(props))


def _looks_like_call(obj: Any) -> bool:
    """Strict shape check for whole-reply JSON: ``name`` plus ``arguments``/``parameters``.

    OpenAI tool definitions (``{"type": "function", "function": {...}}``),
    objects with a ``description``, and objects whose arguments are a JSON
    Schema are not calls.
    """
    if not isinstance(obj, dict) or "function" in obj:
        return False
    if not isinstance(obj.get("name"), str):
        return False
    keys = set(obj)
    if not ({"arguments", "parameters"} & keys) or not keys <= _CALL_KEYS:
        return False
    if "type" in obj and obj["type"] != "function":
        return False
    args = obj.get("arguments", obj.get("parameters"))
    return not _schema_like(args)


# ---------------------------------------------------------------------------
# code regions (fences and inline code) and think regions
# ---------------------------------------------------------------------------

_FENCE_LINE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})[ \t]*([^\s`]*)([^\n]*)$", re.MULTILINE)


@dataclass
class Fence:
    start: int  # start of the opening fence line
    end: int  # end of the closing fence line (or end of text)
    inner_start: int
    inner_end: int
    lang: str
    #: anything in the info string after the language (``title=x.json``)
    info_rest: str = ""
    #: False when the reply ended before the closing fence line
    closed: bool = True


def find_fences(text: str, skip: list[tuple[int, int]] | None = None, limit: int | None = None) -> list[Fence]:
    """Return fenced code blocks. Fence lines inside ``skip`` spans are ignored.

    With ``limit``, stop once that many blocks have been found.
    """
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
                fences.append(
                    Fence(
                        open_m.start(),
                        m.end(),
                        inner_start,
                        m.start(),
                        open_m.group(2).lower(),
                        open_m.group(3).strip(),
                    )
                )
                open_m = None
                if limit is not None and len(fences) >= limit:
                    return fences
    if open_m is not None:
        inner_start = min(open_m.end() + 1, len(text))
        fences.append(
            Fence(
                open_m.start(),
                len(text),
                inner_start,
                len(text),
                open_m.group(2).lower(),
                open_m.group(3).strip(),
                closed=False,
            )
        )
    return fences


_BACKTICKS = re.compile(r"`+")
_SINGLE_SPAN = re.compile(r"`[^`]*`")


def _pair_runs(line: str) -> list[tuple[int, int]]:
    """Pair each backtick run with the next run of the same length (linear)."""
    starts: list[int] = []
    ends: list[int] = []
    for m in _BACKTICKS.finditer(line):
        a, b = m.span()
        starts.append(a)
        ends.append(b)
    n = len(starts)
    nxt = [-1] * n
    last: dict[int, int] = {}
    for i in range(n - 1, -1, -1):
        length = ends[i] - starts[i]
        nxt[i] = last.get(length, -1)
        last[length] = i
    out: list[tuple[int, int]] = []
    i = 0
    while i < n:
        j = nxt[i]
        if j < 0:
            i += 1
        else:
            out.append((starts[i], ends[j]))
            i = j + 1
    return out


def inline_code_spans(text: str) -> list[tuple[int, int]]:
    """Return `code span` ranges, pairing backtick runs of equal length per line.

    Linear time: each run is paired with the next run of the same length on
    its line (CommonMark's rule); an unpaired run is literal text.
    """
    spans: list[tuple[int, int]] = []
    line_start = 0
    for line in text.split("\n"):
        if "`" in line and not _FENCE_LINE.match(line):
            if "``" not in line:
                # Only single backticks: each pairs with the next one (C speed).
                spans.extend(
                    (line_start + a, line_start + b) for a, b in (m.span() for m in _SINGLE_SPAN.finditer(line))
                )
            else:
                spans.extend((line_start + a, line_start + b) for a, b in _pair_runs(line))
        line_start += len(line) + 1
    return spans


_LIST_ITEM = re.compile(r"^[ ]{0,3}(?:[-*+]|\d{1,9}[.)])(?:[ \t]|$)")


def indented_code_spans(text: str, fences: list[Fence]) -> list[tuple[int, int]]:
    """Return CommonMark indented code blocks (4+ spaces or a tab) outside fences.

    A block starts after a blank line (or at the start of the text) and not
    as the continuation of a list item; it runs over following indented and
    blank lines (https://spec.commonmark.org/0.31.2/#indented-code-blocks).
    """
    fence_starts = [f.start for f in fences]
    spans: list[tuple[int, int]] = []
    pos = 0
    prev_blank = True
    in_list = False
    block_start = -1
    block_end = -1
    for line in text.split("\n"):
        start, end = pos, pos + len(line)
        pos = end + 1
        k = bisect.bisect_right(fence_starts, start) - 1
        if k >= 0 and fences[k].start <= start < fences[k].end:
            if block_start != -1:
                spans.append((block_start, block_end))
                block_start = -1
            prev_blank, in_list = False, False
            continue
        if not line.strip():
            prev_blank = True
            continue
        indented = line.startswith(("    ", "\t"))
        if indented and block_start != -1:
            block_end = end
        elif indented and prev_blank and not in_list:
            block_start, block_end = start, end
        else:
            if block_start != -1:
                spans.append((block_start, block_end))
                block_start = -1
            if not indented:
                in_list = bool(_LIST_ITEM.match(line))
        prev_blank = False
    if block_start != -1:
        spans.append((block_start, block_end))
    return spans


def _inside(spans: list[tuple[int, int]], starts: list[int], pos: int) -> bool:
    k = bisect.bisect_right(starts, pos) - 1
    return k >= 0 and spans[k][0] < pos < spans[k][1]


#: Text that never appears in a model's leading reasoning-only prefix but does
#: appear in code, explanations and tool calls. Its presence before a lone
#: </think> means the </think> is not a reasoning terminator.
_NOT_REASONING = re.compile(r"`|<tool_call|<function=|\[TOOL_CALLS\]|<\||<｜|<start_function_call>|^\s*[\[{]")

#: Reasoning modes. "leading" (default) follows vLLM's qwen3 reasoning parser
#: at v0.11.0, which needs both tags:
#: https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/reasoning/qwen3_reasoning_parser.py
#: "lone-close" adds DeepSeek-R1 behaviour, where the chat template puts
#: <think> in the prompt so the output starts with reasoning and only has the
#: closing tag; vLLM's deepseek_r1 parser handles that case:
#: https://github.com/vllm-project/vllm/blob/main/vllm/reasoning/deepseek_r1_reasoning_parser.py
#: https://github.com/vllm-project/vllm/blob/main/vllm/reasoning/basic_parsers.py
REASONING_MODES = ("leading", "lone-close")

#: The header of gpt-oss's final-channel message, right after a leading
#: analysis message (OpenAI harmony guide, "<|start|>{header}<|message|>"):
#: https://developers.openai.com/cookbook/articles/openai-harmony
_HARMONY_FINAL_HEADER = re.compile(r"(?:<\|start\|>assistant)?<\|channel\|>final<\|message\|>")


def _reasoning_close(text: str, inner: int) -> int:
    """Position of the ``</think>`` that ends a leading block, or -1.

    Like vLLM's qwen3 parser this is the first ``</think>``, except that one
    written inside a code span in the reasoning (`` `</think>` ``, the model
    talking about the tag) does not count.
    """
    return _close_outside_code(text, inner, "</think>")


def _close_outside_code(text: str, inner: int, tag: str) -> int:
    """First ``tag`` at or after ``inner`` that is not inside a code span on its line.

    Linear: each line holding a candidate has its code spans computed once,
    and then only the gaps between spans are searched (``tag`` holds no
    backtick, so it can never straddle a span's edge).
    """
    pos = text.find(tag, inner)
    while pos != -1:
        line_start = max(text.rfind("\n", inner, pos) + 1, inner)
        line_end = text.find("\n", pos)
        line_end = len(text) if line_end == -1 else line_end
        cur = pos
        for a, b in inline_code_spans(text[line_start:line_end]):
            a += line_start
            b += line_start
            if b <= cur:
                continue
            if a > cur:
                hit = text.find(tag, cur, a)
                if hit != -1:
                    return hit
            cur = b
        hit = text.find(tag, cur, line_end)
        if hit != -1:
            return hit
        pos = text.find(tag, line_end)
    return -1


def find_think_regions(text: str, mode: str = "leading") -> list[tuple[int, int, int, int]]:
    """Return the leading reasoning block as ``(start, end, inner_start, inner_end)``.

    Reasoning models put their reasoning first, before any answer, so only a
    block at the very start of ``content`` counts:

    * ``<think>...</think>`` starting the reply (Qwen3, QwQ, DeepSeek-R1);
    * an unclosed leading ``<think>`` (the whole reply is reasoning);
    * Gemma 4's leading ``<|channel>thought ... <channel|>`` block
      (https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4);
    * Magistral's leading ``[THINK]...[/THINK]`` (mistral-common special tokens);
    * only with ``mode="lone-close"``: a ``</think>`` with no opening tag,
      when nothing before it looks like code, JSON or tool-call markup.

    ``<think>`` anywhere else (code, inline code, tool arguments, prose) is
    left alone. Callers must also discard a region whose closing tag falls
    inside a parsed tool call (see ``repair._search``).
    """
    lead = len(text) - len(text.lstrip())
    if text.startswith("<think>", lead):
        inner = lead + len("<think>")
        close = _reasoning_close(text, inner)
        if close == -1:
            return [(lead, len(text), inner, len(text))]
        return [(lead, close + len("</think>"), inner, close)]
    for opener in ("<|channel|>analysis<|message|>", "<|start|>assistant<|channel|>analysis<|message|>"):
        if text.startswith(opener, lead):
            # gpt-oss harmony: a leading analysis message is reasoning
            # (https://developers.openai.com/cookbook/articles/openai-harmony)
            inner = lead + len(opener)
            close = text.find("<|end|>", inner)
            if close == -1:
                return [(lead, len(text), inner, len(text))]
            end = close + len("<|end|>")
            # The guide's raw output puts the answer in the next message,
            # whose header goes with the reasoning block:
            #   <|channel|>analysis<|message|>User asks: "What is 2 + 2?" Simple
            #   arithmetic. Provide answer.<|end|><|start|>assistant<|channel|>final<|message|>2 + 2 = 4.<|return|>
            m = _HARMONY_FINAL_HEADER.match(text, end)
            return [(lead, m.end() if m else end, inner, close)]
    for opener, closer in (
        ("<|channel>thought", "<channel|>"),
        # Magistral: mistral-common's SpecialTokens.begin_think / end_think,
        # written before the answer and any [TOOL_CALLS] by
        # InstructTokenizerV13.encode_think and V7's encode_assistant_message
        # (https://github.com/mistralai/mistral-common/blob/main/src/mistral_common/tokens/tokenizers/base.py
        # https://github.com/mistralai/mistral-common/blob/main/src/mistral_common/tokens/tokenizers/instruct.py)
        ("[THINK]", "[/THINK]"),
    ):
        if text.startswith(opener, lead):
            inner = lead + len(opener)
            close = text.find(closer, inner)
            if close == -1:
                return [(lead, len(text), inner, len(text))]
            return [(lead, close + len(closer), inner, close)]
    if mode == "lone-close":
        close = text.find("</think>")
        if close != -1 and "<think>" not in text[:close] and not _NOT_REASONING.search(text[:close]):
            return [(0, close + len("</think>"), 0, close)]
    return []


_NOT_NEWLINE = re.compile(r"[^\n]")


def mask(text: str, spans: list[tuple[int, int]]) -> str:
    """Replace each span with spaces (newlines kept) so offsets stay valid."""
    if not spans:
        return text
    pieces: list[str] = []
    pos = 0
    for a, b in sorted((max(a, 0), min(b, len(text))) for a, b in spans):
        a = max(a, pos)
        if b <= a:
            continue
        pieces.append(text[pos:a])
        pieces.append(_NOT_NEWLINE.sub(" ", text[a:b]))
        pos = b
    pieces.append(text[pos:])
    return "".join(pieces)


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
_FENCE_LANG = re.compile(r"[a-zA-Z_]*")


def _unfence(body: str) -> str:
    """Strip a ```` ```lang ... ``` ```` wrapper around the whole of ``body``.

    A linear scan rather than a regex: a lazy ``(.*?)\\s*```$`` pattern
    backtracks quadratically over long whitespace runs.
    """
    s = body.strip()
    if len(s) < 6 or not s.startswith("```") or not s.endswith("```"):
        return body
    m = _FENCE_LANG.match(s, 3)
    end = m.end() if m else 3
    return s[end:-3].strip()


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
            closed = True
        else:
            calls_end = _DS_CALLS_END.search(text, m.end(), limit)
            stop = calls_end.start() if calls_end else limit
            body, end = text[m.end() : stop], stop
            closed = calls_end is not None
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
            if not closed and not args_text.strip():
                # Cut off after the separator or the name: the arguments never
                # arrived, so there is nothing to recover (never invent {}).
                raise _Bad("tool call was cut off (no arguments and no <｜tool▁call▁end｜>)")
            # Without the end token only complete, balanced JSON is accepted.
            args = _parse_args(args_text, ctx, repairs, allow_truncated=closed and ctx.allow_truncated)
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
                # The JSON is read from the raw text, so a missing bracket can
                # only be at the very end of the reply, with no <|call|> after
                # it: never closed (H1, review 4).
                value, end, fixed = parse_prefix(text, msg + len("<|message|>"), allow_truncated=False)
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
# Some Gemma 4 checkpoints end a call with <turn|> instead of <tool_call|>
# (vLLM gemma4_utils.py accepts both:
# https://github.com/vllm-project/vllm/blob/main/vllm/tool_parsers/gemma4_utils.py).
# Google's own example output follows <tool_call|> with <|tool_response>, which
# is also a stop sequence, so it ends a call too
# (https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4).
_GEMMA_END = re.compile(r"<tool_call\|>|<end_function_call>|<turn\|>|<\|tool_response>")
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
        closed = end_m is not None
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
                if not closed:
                    # cut off after the name: the arguments never arrived
                    raise _Bad("tool call was cut off (no arguments and no <tool_call|>)")
                args: dict[str, Any] = {}
            else:
                if not closed and not body.startswith("{"):
                    raise _Bad("tool call was cut off (no <tool_call|>)")
                try:
                    # Without an end token only a complete, balanced body is accepted.
                    value, fixed = loads(_gemma_to_json(body), allow_truncated=closed and ctx.allow_truncated)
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
                    # no closing marker in this format: only balanced JSON counts
                    value, end, fixed = parse_prefix(text, j, allow_truncated=False)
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
                    value, end, fixed = parse_prefix(text, head.end(), allow_truncated=False)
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
# Parameter boundaries follow vLLM's parser exactly (a value ends at the first
# </parameter> or at the next <parameter=); a repeated or undeclared parameter
# name is refused rather than allowed to override an earlier value. A function
# ends at the </function> that is followed by </tool_call>, another
# <function=...> or the end of the reply, so values that contain <tool_call>
# or <function=...> text survive.
# Qwen3-Coder sometimes drops the opening <tool_call> (QwenLM/Qwen3-Coder#475),
# so a bare <function=...>...</function> is accepted when the name matches.
#
# Llama 3.1 custom-tool function tags (Meta's prompt format page,
# https://dev.meta.ai/llama/docs/model-cards-and-prompt-formats/llama3_1):
#   <function=spotify_trending_songs>{"n": "5"}</function>
# share the <function=NAME> opener; a JSON object body selects this format.
# ---------------------------------------------------------------------------

_TC_OPEN = "<tool_call>"
_TC_CLOSE = "</tool_call>"
# Names are bounded so that a long line of unterminated "<function=" text
# cannot make each match scan to the end of the line (quadratic).
_FUNC_OPEN = re.compile(r"<function=([^>\n]{1,256})>")
_FUNC_END = re.compile(r"</function>(?=[ \t\r\n]*(?:</tool_call>|<function=|<tool_call>|<\|eom_id\|>|<\|eot_id\|>|$))")
_PARAM_OPEN = re.compile(r"<parameter=([^>\n]{1,256})>")
_PARAM_CLOSE = "</parameter>"
_WS = " \t\r\n"


def _first_end_after(ends: list[re.Match[str]], pos: int) -> re.Match[str] | None:
    k = _bisect_matches(ends, pos)
    return ends[k] if k < len(ends) else None


def _bisect_matches(ends: list[re.Match[str]], pos: int) -> int:
    lo, hi = 0, len(ends)
    while lo < hi:
        mid = (lo + hi) // 2
        if ends[mid].start() < pos:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _skip_ws(text: str, i: int, limit: int | None = None) -> int:
    limit = len(text) if limit is None else limit
    while i < limit and text[i] in _WS:
        i += 1
    return i


def _xml_value(raw: str, prop: Any, repairs: list[str]) -> Any:
    # The format's own trimming rule (vLLM): one leading and one trailing line
    # break. CRLF and lone CR count as one line break; line breaks inside the
    # value are kept exactly.
    for nl in ("\r\n", "\n", "\r"):
        if raw.startswith(nl):
            raw = raw[len(nl) :]
            break
    for nl in ("\r\n", "\n", "\r"):
        if raw.endswith(nl):
            raw = raw[: -len(nl)]
            break
    t = prop.get("type") if isinstance(prop, dict) else None
    types = [t] if isinstance(t, str) else [x for x in t if isinstance(x, str)] if isinstance(t, list) else []
    if not types or "string" in types:
        return raw
    s = raw.strip()
    if s.lower() == "null" and ("null" in types or len(types) == 1):
        return None
    for ty in types:
        if ty in {"integer", "number"}:
            # Only a value written exactly as a JSON number (ASCII digits, no
            # "+", "_" or leading zeros) becomes a number, and it keeps its
            # text; anything else stays a string.
            n = number_from_text(s)
            if n is not None and (ty == "number" or isinstance(n, int)):
                return n
            continue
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


def _xml_params(
    text: str, start: int, stop: int, schema: dict[str, Any], repairs: list[str], function_closed: bool = True
) -> dict[str, Any]:
    """Parse ``<parameter=K>V</parameter>`` pairs in ``text[start:stop]``.

    A value ends at the first ``</parameter>``. Where vLLM would also end it
    at the next ``<parameter=`` (and quietly let a later parameter override an
    earlier one), this refuses instead:

    * ``<parameter=`` text before the value's ``</parameter>`` (a value that
      mentions the format) makes the call unparsed, whatever the schema says,
      so no argument name is ever taken from inside a value;
    * a repeated name, an undeclared name (closed schema) or stray text
      between parameters makes the call unparsed, so a write is never
      redirected or truncated;
    * a last value without ``</parameter>`` is only accepted when
      ``</function></tool_call>`` closes the call (``function_closed``);
      otherwise the call may have been cut off inside the value.
    """
    props = schema.get("properties")
    props = props if isinstance(props, dict) else {}
    extra_ok = not props or schema.get("additionalProperties") not in (None, False)
    args: dict[str, Any] = {}
    i = _skip_ws(text, start, stop)
    while i < stop:
        m = _PARAM_OPEN.match(text, i, stop)
        if not m:
            raise _Bad(f"unexpected text inside <function=...>: {text[i : min(stop, i + 40)]!r}")
        key = m.group(1).strip()
        if key in args:
            raise _Bad(f"parameter {key!r} appears twice (a value may contain parameter markup)")
        if key not in props and not extra_ok:
            raise _Bad(f"parameter {key!r} is not in the tool's schema")
        value_start = m.end()
        close = text.find(_PARAM_CLOSE, value_start, stop)
        nxt = text.find("<parameter=", value_start, stop if close == -1 else close)
        if nxt != -1:
            raise _Bad(
                f"value of {key!r} contains <parameter= text (or lacks </parameter>): not split, left unrepaired"
            )
        if close != -1:
            value_end, i = close, _skip_ws(text, close + len(_PARAM_CLOSE), stop)
        else:
            if not function_closed:
                raise _Bad(f"value of {key!r} has no </parameter> (and no </function></tool_call>): may be cut off")
            value_end = i = stop
            repairs.append("missing </parameter>")
        args[key] = _xml_value(text[value_start:value_end], props.get(key), repairs)
    return args


def _function_block(
    text: str, i: int, ctx: Context, repairs: list[str], ends: list[re.Match[str]] | None = None
) -> tuple[str, str, dict[str, Any], int]:
    """Parse one ``<function=NAME>...</function>`` starting at ``i``.

    Returns ``(fmt, name, args, end)``. The body is either Qwen3-Coder XML
    parameters or (Llama 3.1 function tags) one JSON object.
    """
    m = _FUNC_OPEN.match(text, i)
    if not m:
        raise _Bad("expected <function=NAME>")
    resolved = _resolve(m.group(1).strip(), ctx)
    body_start = m.end()
    fe = _first_end_after(ends, body_start) if ends is not None else _FUNC_END.search(text, body_start)
    if fe:
        body_end, end = fe.start(), fe.end()
    else:
        close = text.find(_TC_CLOSE, body_start)
        if close == -1:
            # Neither </function> nor </tool_call>: the reply stopped inside
            # the call, so values (or whole parameters) may be missing.
            raise _Bad("tool call was cut off (no </function> or </tool_call>)")
        body_end = end = close
        if text.find("</function>", body_start, body_end) != -1:
            raise _Bad("unexpected text after </function>")
        if not ctx.allow_truncated:
            raise _Bad("tool call was cut off (no </function>)")
        repairs.append("missing </function>")
    lead = _skip_ws(text, body_start, body_end)
    if lead < body_end and text[lead] == "{":
        try:
            value, after, fixed = parse_prefix(text, lead, allow_truncated=False)
        except JSONRepairError as exc:
            raise _Bad(f"function arguments are not valid JSON ({exc})") from None
        if _skip_ws(text, after, body_end) != body_end:
            raise _Bad("unexpected text after the JSON arguments in <function=...>")
        repairs.extend(fixed)
        return "llama_function_tag", resolved, _parse_args(value, ctx, repairs), end
    schema = ctx.tools.schema(resolved)
    # A last value without </parameter> is only trusted when both closing tags
    # follow it: "</function>" alone at the end of the reply may be text inside
    # a value that was cut off right there.
    double_close = fe is not None and text.startswith(_TC_CLOSE, _skip_ws(text, fe.end()))
    args = _xml_params(text, body_start, body_end, schema, repairs, function_closed=double_close)
    return "qwen3_coder_xml", resolved, args, end


def _parse_json_sequence(
    body: str,
    ctx: Context,
    repairs: list[str],
    *,
    stop_at_text: bool = False,
    start: int = 0,
    allow_truncated: bool = False,
) -> tuple[list[tuple[str, dict[str, Any]]], int]:
    """Parse one or more JSON call objects. Returns ``(calls, end_offset)``.

    With ``stop_at_text`` parsing starts at ``start`` and ends at the first
    character that cannot start another JSON value (used for
    ``<|python_tag|>`` followed by prose); the offset returned is absolute.
    ``allow_truncated`` lets a missing final bracket be closed; callers set it
    only when the format's closing marker follows ``body``.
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
        fast = None if stop_at_text else strict_prefix(body, i)  # body is one call's text here
        if fast is not None:
            value, i = fast
            fixed = []
        else:
            try:
                value, i, fixed = parse_prefix(body, i, allow_truncated=allow_truncated and ctx.allow_truncated)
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

    func_ends = list(_FUNC_END.finditer(text)) if "</function>" in text else []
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
        lead_i = _skip_ws(text, body_start)
        try:
            if text.startswith("<function=", lead_i):
                # Structural parse: values may contain <tool_call> or
                # <function=...> text, so the first </tool_call> is not trusted.
                parsed = []
                i = lead_i
                while text.startswith("<function=", i):
                    fmt, name, args, i = _function_block(text, i, ctx, repairs, func_ends)
                    parsed.append((name, args))
                    i = _skip_ws(text, i)
                if text.startswith(_TC_CLOSE, i):
                    end = i + len(_TC_CLOSE)
                elif i >= len(text) or text.startswith(_TC_OPEN, i):
                    end = i
                else:
                    raise _Bad(f"unexpected text after </function>: {text[i : i + 40]!r}")
            elif text[lead_i : lead_i + 1] in ("{", "[", "`"):
                fmt = "hermes"
                try:
                    # Without </tool_call> the JSON itself must be complete
                    # and balanced: "<tool_call>{"name": "f"" was cut off,
                    # and its arguments are never invented (H1, review 4).
                    parsed, _ = _parse_json_sequence(body, ctx, repairs, allow_truncated=closed_tag)
                except _Bad as first:
                    # An argument string may itself contain "</tool_call>" (for
                    # example a file being written). Parse the JSON from the
                    # opening tag and accept it only if a closing tag follows.
                    retry: list[str] = []
                    try:
                        parsed, after = _parse_json_sequence(text, ctx, retry, stop_at_text=True, start=body_start)
                    except _Bad:
                        raise first from None
                    k = _skip_ws(text, after)
                    if not text.startswith(_TC_CLOSE, k):
                        raise first from None
                    end = k + len(_TC_CLOSE)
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
    # <function=...> blocks outside any <tool_call>: Qwen3-Coder with the
    # opening tag missing, or Llama 3.1 function tags.
    starts = list(_FUNC_OPEN.finditer(text)) if func_ends else []
    consumed_starts = [a for a, _ in consumed]
    bare_until = 0
    for m in starts:
        k = bisect.bisect_right(consumed_starts, m.start()) - 1
        if (k >= 0 and consumed[k][0] <= m.start() < consumed[k][1]) or m.start() < bare_until:
            continue
        if ctx.tools.resolve(m.group(1).strip()) is None:
            continue  # weak evidence without the wrapper: ignore, do not flag
        repairs = []
        fe = _first_end_after(func_ends, m.end())
        if fe is None:
            continue  # unclosed and unwrapped: not confident it is a call
        try:
            fmt, name, args, end = _function_block(text, m.start(), ctx, repairs, func_ends)
            k = _skip_ws(text, end)
            if text.startswith(_TC_CLOSE, k):
                end = k + len(_TC_CLOSE)
            if fmt == "qwen3_coder_xml":
                repairs.insert(0, "missing <tool_call> wrapper")
            out.calls.append(Call(fmt, name, args, m.start(), end, repairs))
            bare_until = end
        except _Bad as exc:
            out.failures.append(Failure("function_tag", m.start(), str(exc)))
            # skip any <function= inside this broken block (keeps this linear)
            bare_until = fe.end()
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
                # The JSON is parsed verbatim from the raw text: tokens such as
                # <|eot_id|> inside argument strings are part of the arguments.
                # Parsing stops at the first character that cannot continue a
                # JSON sequence (for example the <|eom_id|> after it).
                parsed, end = _parse_json_sequence(text, ctx, repairs, stop_at_text=True, start=j)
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
# with tools but has no native tool tokens. To avoid turning examples into
# calls, the fence must be the entire reply (no prose before or after), and a
# ```json payload must have exactly the call shape (see _looks_like_call).
# ---------------------------------------------------------------------------

_TOOL_FENCE_LANGS = {"tool_call", "tool_calls", "tool", "function_call", "tool_code"}
_JSON_FENCE_LANGS = {"json", "jsonc", "json5", ""}


def extract_fenced(text: str, ctx: Context) -> Extraction:
    out = Extraction()
    stripped = text.strip()
    if not stripped.startswith(("```", "~~~")):
        return out
    fences = find_fences(text, limit=2)
    if len(fences) != 1:
        return out
    f = fences[0]
    start = len(text) - len(text.lstrip())
    if f.start != start or f.end != start + len(stripped):
        return out  # prose before or after the block: an explanation
    if not f.closed:
        # The reply stopped inside the block: never a complete call. A
        # tool-call fence is reported (unparsed); a JSON fence is just text.
        if f.lang in _TOOL_FENCE_LANGS:
            out.failures.append(Failure("fenced_json", f.start, "tool call was cut off (no closing fence)"))
        return out
    if f.info_rest:
        return out  # ```json title=example.json: a file being shown, not a call
    inner = text[f.inner_start : f.inner_end]
    repairs: list[str] = []
    if f.lang in _TOOL_FENCE_LANGS:
        try:
            parsed, _ = _parse_json_sequence(inner, ctx, repairs, allow_truncated=True)
        except _Bad as exc:
            out.failures.append(Failure("fenced_json", f.start, str(exc)))
            return out
    elif f.lang in _JSON_FENCE_LANGS:
        try:
            value, fixed = loads(inner.strip(), allow_truncated=False)
        except JSONRepairError:
            return out
        items = value if isinstance(value, list) else [value]
        if not items or not all(_looks_like_call(o) for o in items):
            return out
        try:
            parsed = [_call_from_obj(o, ctx, repairs) for o in items]
        except _Bad as exc:
            out.failures.append(Failure("fenced_json", f.start, str(exc)))
            return out
        repairs.extend(fixed)
    else:
        return out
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

_WHOLE_FENCE = re.compile(r"^```[A-Za-z_]*[ \t]*\r?\n(.*?)\r?\n?```$", re.DOTALL)
_TRAILING_TOKENS = ("<|eom_id|>", "<|eot_id|>", "</tool_call>", "<|python_end|>")
_LEADING_TOKENS = re.compile(r"^\s*(?:<\|python_tag\|>|<\|python_start\|>|<tool_call>)\s*")


def _strip_trailing_tokens(body: str) -> str:
    """Peel trailing whitespace and Llama/Hermes end tokens off ``body``.

    A loop over ``endswith`` rather than a ``(\\s*token)+\\s*$`` search, which
    backtracks quadratically over any long whitespace run in the reply
    (M1, review 4). Each step removes at least one character.
    """
    end = len(body)
    while True:
        while end > 0 and body[end - 1].isspace():
            end -= 1
        for tok in _TRAILING_TOKENS:
            if body.endswith(tok, 0, end):
                end -= len(tok)
                break
        else:
            return body[:end]


def _whole_payload(text: str) -> tuple[int, int, str] | None:
    """Return ``(start, end, payload)`` for the non-blank body of ``text``."""
    stripped = text.strip()
    if not stripped:
        return None
    start = len(text) - len(text.lstrip())
    end = start + len(stripped)
    body = stripped
    lead = _LEADING_TOKENS.match(body)
    if lead:
        body = body[lead.end() :]
    body = _strip_trailing_tokens(body)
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
        # No closing marker in this format: only balanced JSON is a call.
        value, fixed = loads(body, allow_truncated=False)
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
                args[kw.arg] = _py_json_value(kw.value, body)
            except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                return out  # not a JSON value (a set, bytes, a name...): not a call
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


# End-of-turn / end-of-call tokens that may leak next to a call. <|tool_response>
# follows a Gemma 4 call in Google's own example and is a stop sequence
# (https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4).
_END_TOKENS = re.compile(
    r"<\|im_end\|>|<\|endoftext\|>|</s>|<\|eot_id\|>|<\|eom_id\|>|<eom_id>|<eot_id>|<\|end\|>|<\|return\|>"
    r"|<\|call\|>|<end_of_turn>|<turn\|>|<\|tool_response>|<｜end▁of▁sentence｜>"
)


# One character or token per repetition (no nested quantifier).
_TRAILING_RUN = re.compile(
    r"(?:[ \t\r\n]|"
    + _END_TOKENS.pattern
    + "|"
    + _ds("tool calls end")
    + "|"
    + _ds("tool calls begin")
    + "|"
    + _ds("end of sentence")
    + ")*"
)
_PRE_CALL_TOKEN = re.compile(_ds("tool calls begin") + r"$")


def removal_span(text: str, ex: Extraction, limit: int | None = None) -> tuple[int, int]:
    """The one span to delete from ``text`` for the recovered calls.

    It covers the call markup itself, the whitespace that joins it to the
    prose before it, anything between the calls (only whitespace or
    end-of-turn tokens can be there, see ``_filter_position``) and the run of
    whitespace and end-of-turn tokens right after the last call. Nothing
    else in the reply is touched.
    """
    limit = len(text) if limit is None else limit
    start = min(c.start for c in ex.calls)
    last = max(c.end for c in ex.calls)
    while True:
        s2 = start
        while s2 > 0 and text[s2 - 1] in " \t\r\n":
            s2 -= 1
        m = _PRE_CALL_TOKEN.search(text, max(0, s2 - 40), s2)
        if m:
            start = m.start()
            continue
        start = s2
        break
    m2 = _TRAILING_RUN.match(text, last, limit)
    end = m2.end() if m2 else last
    return start, max(end, last)


_SENTENCE_END = ".!?:。：！？"


_MD = None


def _markdown() -> Any:
    global _MD
    if _MD is None:
        from markdown_it import MarkdownIt

        # Only block structure is needed (code blocks and the extent of each
        # inline block); code spans are found by _code_spans, so the costly
        # inline phase is switched off.
        _MD = MarkdownIt("commonmark").disable("inline")
    return _MD


_LINE_BREAK = re.compile(r"\r\n|\r|\n")
# Conservative: any line (after LF, CRLF or a lone CR) whose leading run of spaces, tabs, block-quote and
# list-marker characters holds a tab or 4 spaces might hold indented code.
# (Linear: ``^`` only matches at line starts, and backtracking stays inside
# one line's leading run.)
_MAYBE_INDENTED = re.compile(r"(?:^|\r)[ >*+\-.)0-9]*(?:\t|    )", re.MULTILINE)


def code_regions(text: str) -> list[tuple[int, int]]:
    """Character ranges of code in ``text``, found with a CommonMark parser.

    Fenced and indented code blocks come from markdown-it-py's block tokens
    (``fence``, ``code_block``), so blocks nested in lists and block quotes
    are found as CommonMark defines them
    (https://spec.commonmark.org/0.31.2/#indented-code-blocks). Code spans
    are found inside each inline block (paragraph, heading) with the
    CommonMark backtick-string rule, across line breaks.
    """
    if "`" not in text and "~~~" not in text and not _MAYBE_INDENTED.search(text):
        # No backtick, no tilde fence and no line indented by 4+ columns
        # (after any block-quote or list markers): CommonMark has no code
        # here, so the parser need not walk a large reply line by line.
        return []
    line_starts = [0] + [m.end() for m in _LINE_BREAK.finditer(text)]
    line_starts.append(len(text) + 1)

    def char_range(first: int, last: int) -> tuple[int, int]:
        return line_starts[first], min(line_starts[min(last, len(line_starts) - 1)], len(text))

    regions: list[tuple[int, int]] = []
    for tok in _markdown().parse(text):
        if tok.map is None:
            continue
        if tok.type in ("fence", "code_block"):
            regions.append(char_range(tok.map[0], tok.map[1]))
        elif tok.type == "inline" and "`" in tok.content:
            a, b = char_range(tok.map[0], tok.map[1])
            regions.extend(_code_spans(text, a, b))
    regions.sort()
    return regions


_BACKTICK_RUN = re.compile(r"`+")


def _code_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """CommonMark code spans in ``text[start:end]`` (one inline block).

    A backtick string opens a span that ends at the next backtick string of
    the same length; a backslash before an opener escapes its first backtick.
    Linear: each run is paired with the next run of equal length.
    """
    runs: list[tuple[int, int, bool]] = []
    for m in _BACKTICK_RUN.finditer(text, start, end):
        a, b = m.start(), m.end()
        slashes = 0
        k = a - 1
        while k >= start and text[k] == "\\":
            slashes += 1
            k -= 1
        runs.append((a, b, slashes % 2 == 1))
    nxt: list[int | None] = [None] * len(runs)
    last: dict[int, int] = {}
    for i in range(len(runs) - 1, -1, -1):
        length = runs[i][1] - runs[i][0]
        nxt[i] = last.get(length)
        last[length] = i
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(runs):
        a, _, escaped = runs[i]
        if escaped:
            i += 1  # an escaped opener is literal text (conservatively)
            continue
        j = nxt[i]
        if j is None:
            i += 1
            continue
        spans.append((a, runs[j][1]))
        i = j + 1
    return spans


def _filter_code(text: str, ex: Extraction) -> Extraction:
    """Drop calls/failures that start inside code (CommonMark rules).

    Calls shown inside code are examples, never calls (fenced JSON that is
    the whole reply is handled by ``extract_fenced``). The calls' own text is
    masked first, so their arguments cannot open or close code.
    """
    if not ex.calls and not ex.failures:
        return ex
    masked = text
    if ex.calls:
        # Each call becomes one line of "x": its arguments cannot open or
        # close code, and the CommonMark parser does not walk the lines of a
        # large argument (a 1 MB file being written) one by one. Only text
        # before a call decides whether the call starts inside code.
        pieces: list[str] = []
        pos = 0
        for a, b in sorted((c.start, min(c.end, len(text))) for c in ex.calls):
            a = max(a, pos)
            if b <= a:
                continue
            pieces.append(text[pos:a])
            pieces.append("x" * (b - a))
            pos = b
        pieces.append(text[pos:])
        masked = "".join(pieces)
    regions = code_regions(masked)
    starts = [a for a, _ in regions]

    def in_code(pos: int) -> bool:
        # Code blocks and code spans never overlap, so one bisect is enough.
        k = bisect.bisect_right(starts, pos) - 1
        return k >= 0 and regions[k][0] <= pos < regions[k][1]

    kept = Extraction(extra_spans=list(ex.extra_spans), cleanups=list(ex.cleanups))
    kept.calls = [c for c in ex.calls if not in_code(c.start)]
    kept.failures = [f for f in ex.failures if not in_code(f.start)]
    return kept


def _clean(text: str, ex: Extraction) -> str:
    for clean in ex.cleanups:
        text = clean(text)
    return _END_TOKENS.sub("", text)


def _starts_cleanly(
    text: str, pos: int, ex: Extraction, window: int | None = None, original: str | None = None
) -> bool:
    """A call must start the reply, a line, or follow the end of a sentence.

    Rejects markup quoted mid-sentence ("Qwen emits <tool_call>... and ...").
    ``window`` bounds the look-back (used for failures, to stay linear).
    """
    src = text if original is None else original
    floor = max(0, pos - 512)  # bounded look-back keeps this linear overall
    line_start = max(src.rfind("\n", floor, pos), src.rfind("\r", floor, pos), floor - 1) + 1
    indent = src[line_start:pos]
    if not indent.strip(" \t") and len(indent.expandtabs(4)) >= 4:
        # Markup indented by 4+ columns is an example (indented or list-nested
        # code, or a list continuation); real calls start at column 0 or after
        # prose on their line.
        return False
    lo = 0 if window is None else max(0, pos - window)
    before = _clean(text[lo:pos], ex).rstrip(" \t\r")
    return not before.strip() or before[-1] == "\n" or before[-1] in _SENTENCE_END


def _filter_position(text: str, ex: Extraction) -> Extraction:
    """Keep the calls only if they form the end of the reply.

    Real tool calls end a model turn: only whitespace or end-of-turn tokens
    may follow, and only whitespace may separate calls. Anything else means
    the markup is part of an explanation, so nothing is converted.
    """
    # A failure right after a parsed call (e.g. a second <tool_call> naming an
    # unknown tool) still starts cleanly: mask the calls before looking back.
    masked = mask(text, [(c.start, c.end) for c in ex.calls]) if ex.failures else text
    failures = [f for f in ex.failures if _starts_cleanly(masked, f.start, ex, window=512, original=text)]
    if not ex.calls:
        return Extraction(failures=failures, cleanups=ex.cleanups)
    spans = sorted((c.start, c.end) for c in ex.calls if c.end > c.start)
    ok = _starts_cleanly(text, spans[0][0], ex)
    for (_, prev_end), (nxt_start, _) in itertools.pairwise(spans):
        if nxt_start > prev_end and _clean(text[prev_end:nxt_start], ex).strip():
            ok = False
    last_end = max(b for _, b in spans)
    if _clean(text[last_end:], ex).strip():
        ok = False
    if not ok:
        return Extraction(failures=failures, cleanups=ex.cleanups)
    return Extraction(calls=ex.calls, failures=failures, extra_spans=ex.extra_spans, cleanups=ex.cleanups)


#: A reply with more call markers than this, for one format, is left
#: unrepaired without parsing each one. Real replies hold a handful of calls;
#: thousands of markers are degenerate output, and parsing every one of them
#: in Python would hold up the worker for a large reply.
MAX_CALL_MARKERS = 1000

_MARKERS: dict[Callable[[str, Context], Extraction], tuple[tuple[str, Any], ...]] = {
    extract_deepseek: (("deepseek", _DS_CALL_BEGIN),),
    extract_harmony: (("harmony", _HARMONY_TO),),
    extract_gemma: (("gemma", _GEMMA_START),),
    extract_mistral: (("mistral", _MISTRAL_TOKEN),),
    extract_tool_call_tags: (("tool_call_tag", _TC_OPEN), ("function_tag", "<function=")),
    extract_python_tag: (("llama_json", _PY_TAG),),
}


def _too_many_markers(fn: Callable[[str, Context], Extraction], text: str) -> Extraction | None:
    for fmt, marker in _MARKERS.get(fn, ()):
        if isinstance(marker, str):
            many = text.count(marker) > MAX_CALL_MARKERS
            first = text.find(marker)
        else:
            found = list(itertools.islice(marker.finditer(text), MAX_CALL_MARKERS + 1))
            many = len(found) > MAX_CALL_MARKERS
            first = found[0].start() if found else -1
        if many:
            reason = f"more than {MAX_CALL_MARKERS} tool call markers; left unrepaired"
            return Extraction(failures=[Failure(fmt, first, reason)])
    return None


def call_markup(text: str) -> str | None:
    """The format of the first tool call marker anywhere in ``text`` (also in
    code or mid-sentence), or ``None``. A cut-off reply that is only
    reasoning holding such markup is returned exactly as it was sent."""
    first: tuple[int, str] | None = None
    pairs = [p for ps in _MARKERS.values() for p in ps] + [("deepseek", _DS_CALLS_BEGIN)]
    for fmt, marker in pairs:
        if isinstance(marker, str):
            pos = text.find(marker)
        else:
            m = marker.search(text)
            pos = m.start() if m else -1
        if pos != -1 and (first is None or pos < first[0]):
            first = (pos, fmt)
    return first[1] if first else None


def extract_tagged(text: str, ctx: Context) -> Extraction:
    """Run the marker-based extractors; the first one that finds anything wins."""
    for fn in TAGGED:
        ex = _too_many_markers(fn, text) or fn(text, ctx)
        if ex:
            ex = _filter_position(text, _filter_code(text, ex))
            if ex:
                return ex
    return Extraction()


def extract(text: str, ctx: Context) -> Extraction:
    """Find tool calls in ``text``. See the module docstring for the rules."""
    if not text or not ctx.tools:
        return Extraction()
    ex = extract_tagged(text, ctx)
    if ex or not ctx.allow_whole:
        return ex
    for fn in WHOLE:
        ex = fn(text, ctx)
        if ex:
            return ex
    return Extraction()
