"""Lenient JSON parsing for tool-call arguments emitted by local models.

Pure functions, no I/O. The parser is a small recursive-descent reader that
accepts strict JSON plus the slips open-weight models commonly make:

* trailing commas in objects and arrays
* single-quoted strings
* Python literals ``True`` / ``False`` / ``None``
* unquoted object keys (``{path: "a.py"}``)
* raw newlines, tabs and carriage returns inside strings
* unknown backslash escapes (kept literally, e.g. ``\\d`` in a regex)
* missing closing ``}`` / ``]`` at the very end of the text, but only when the
  text stops right after a complete value (never inside a string or a number,
  never after a key or a colon), so nothing is invented

Every repair is recorded so callers can report what was changed. If the text
cannot be repaired without guessing, :class:`JSONRepairError` is raised.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from .jsontext import decode_deep, float_hook, int_hook

__all__ = ["JSONRepairError", "loads", "parse_prefix", "strict_prefix"]

# ASCII digits only: \d would also take Arabic-Indic or full-width digits.
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
# Unambiguous (``\d+(?:\.\d*)?`` rather than ``\d+\.?\d*``) so a long digit
# run that does not end the text fails in linear time.
_TRAILING_NUMBER = re.compile(r"(?<![\w\"'])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d*)?$|[-+]$")
# runs of string characters that need no escape handling or repair note
_PLAIN_DQ = re.compile(r'[^"\\\n\r\t]+')
_PLAIN_SQ = re.compile(r"[^'\\\n\r\t]+")
# a complete string (either quote, escapes skipped) or one bracket
_BRACKET_OR_STRING = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"|\'[^\'\\]*(?:\\.[^\'\\]*)*\'|[{}\[\]]', re.DOTALL)
_IDENT = re.compile(r"[A-Za-z_$][A-Za-z0-9_$\-]*")
_WS = " \t\r\n"
_LITERALS = {
    "true": (True, None),
    "false": (False, None),
    "null": (None, None),
    "True": (True, "python literal True"),
    "False": (False, "python literal False"),
    "None": (None, "python literal None"),
}
_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


def _reject_constant(name: str) -> Any:
    # json accepts NaN/Infinity, which are not JSON and break agents' parsers.
    raise ValueError(f"{name} is not valid JSON")


class JSONRepairError(ValueError):
    """Raised when text cannot be turned into JSON without guessing."""


def _finite_float(raw: str) -> float:
    """A float that keeps its text (``1.50`` stays ``1.50``, see jsontext)."""
    value = float_hook(raw)
    if not math.isfinite(value):
        # 1e999 would become Infinity, which is not JSON
        raise JSONRepairError(f"number {raw[:20]!r} is out of range")
    return value


def _number(raw: str) -> int | float:
    if "." in raw or "e" in raw or "E" in raw:
        return _finite_float(raw)
    try:
        return int_hook(raw)
    except ValueError:  # more digits than Python's int conversion limit
        raise JSONRepairError(f"number with {len(raw)} digits is too long") from None


class _Truncated(Exception):
    """Internal: end of input reached right after a complete value."""


class _Parser:
    def __init__(self, text: str, pos: int, allow_truncated: bool) -> None:
        self.text = text
        self.pos = pos
        self.allow_truncated = allow_truncated
        self.repairs: list[str] = []
        self.closed = 0

    # -- helpers -----------------------------------------------------------
    def _fail(self, message: str) -> JSONRepairError:
        return JSONRepairError(f"{message} at position {self.pos}")

    def _note(self, repair: str) -> None:
        if repair not in self.repairs:
            self.repairs.append(repair)

    def skip_ws(self) -> None:
        text, n = self.text, len(self.text)
        while self.pos < n and text[self.pos] in _WS:
            self.pos += 1

    def _at_end(self) -> bool:
        return self.pos >= len(self.text)

    # -- grammar -----------------------------------------------------------
    def value(self) -> Any:
        self.skip_ws()
        if self._at_end():
            raise self._fail("unexpected end of input, expected a value")
        ch = self.text[self.pos]
        if ch == "{":
            return self.obj()
        if ch == "[":
            return self.arr()
        if ch in "\"'":
            return self.string()
        m = _NUMBER.match(self.text, self.pos)
        if m and (ch == "-" or ch.isdigit()):
            self.pos = m.end()
            return _number(m.group(0))
        m = _IDENT.match(self.text, self.pos)
        if m and m.group(0) in _LITERALS:
            value, repair = _LITERALS[m.group(0)]
            if repair:
                self._note(repair)
            self.pos = m.end()
            return value
        raise self._fail(f"unexpected character {ch!r}")

    def _end_of_container(self, closer: str) -> None:
        """Called when input ends inside a container after a complete value."""
        if not self.allow_truncated:
            raise self._fail(f"unexpected end of input, missing {closer!r}")
        raise _Truncated()

    def obj(self) -> dict[str, Any]:
        self.pos += 1  # '{'
        result: dict[str, Any] = {}
        self.skip_ws()
        if not self._at_end() and self.text[self.pos] == "}":
            self.pos += 1
            return result
        while True:
            self.skip_ws()
            if self._at_end():
                raise self._fail("unexpected end of input, expected a key")
            ch = self.text[self.pos]
            if ch in "\"'":
                key = self.string()
            else:
                m = _IDENT.match(self.text, self.pos)
                if not m:
                    raise self._fail(f"expected an object key, got {ch!r}")
                key = m.group(0)
                self.pos = m.end()
                self._note("unquoted key")
            self.skip_ws()
            if self._at_end() or self.text[self.pos] != ":":
                raise self._fail("expected ':' after object key")
            self.pos += 1
            result[key] = self.value()
            self.skip_ws()
            if self._at_end():
                self._end_of_container("}")
            ch = self.text[self.pos]
            if ch == "}":
                self.pos += 1
                return result
            if ch != ",":
                raise self._fail(f"expected ',' or '}}', got {ch!r}")
            self.pos += 1
            self.skip_ws()
            if self._at_end():
                self._note("trailing comma")
                self._end_of_container("}")
            if self.text[self.pos] == "}":
                self._note("trailing comma")
                self.pos += 1
                return result

    def arr(self) -> list[Any]:
        self.pos += 1  # '['
        result: list[Any] = []
        self.skip_ws()
        if not self._at_end() and self.text[self.pos] == "]":
            self.pos += 1
            return result
        while True:
            result.append(self.value())
            self.skip_ws()
            if self._at_end():
                self._end_of_container("]")
            ch = self.text[self.pos]
            if ch == "]":
                self.pos += 1
                return result
            if ch != ",":
                raise self._fail(f"expected ',' or ']', got {ch!r}")
            self.pos += 1
            self.skip_ws()
            if self._at_end():
                self._note("trailing comma")
                self._end_of_container("]")
            if self.text[self.pos] == "]":
                self._note("trailing comma")
                self.pos += 1
                return result

    def string(self) -> str:
        quote = self.text[self.pos]
        if quote == "'":
            self._note("single-quoted string")
        self.pos += 1
        out: list[str] = []
        text, n = self.text, len(self.text)
        plain = _PLAIN_DQ if quote == '"' else _PLAIN_SQ
        while True:
            # copy a run of ordinary characters in one step (C speed)
            m = plain.match(text, self.pos)
            if m:
                out.append(m.group())
                self.pos = m.end()
            if self.pos >= n:
                # Never close a truncated string: the value would be a guess.
                raise self._fail("unterminated string")
            ch = text[self.pos]
            if ch == quote:
                self.pos += 1
                return "".join(out)
            if ch == "\\":
                if self.pos + 1 >= n:
                    raise self._fail("unterminated string")
                esc = text[self.pos + 1]
                if esc in _ESCAPES:
                    out.append(_ESCAPES[esc])
                    self.pos += 2
                elif esc == "'":
                    out.append("'")
                    self.pos += 2
                elif esc == "u":
                    hexdigits = text[self.pos + 2 : self.pos + 6]
                    if len(hexdigits) == 4 and all(c in "0123456789abcdefABCDEF" for c in hexdigits):
                        code = int(hexdigits, 16)
                        self.pos += 6
                        # Combine a UTF-16 surrogate pair when present.
                        if 0xD800 <= code <= 0xDBFF and text[self.pos : self.pos + 2] == "\\u":
                            low = text[self.pos + 2 : self.pos + 6]
                            if len(low) == 4 and all(c in "0123456789abcdefABCDEF" for c in low):
                                low_code = int(low, 16)
                                if 0xDC00 <= low_code <= 0xDFFF:
                                    code = 0x10000 + ((code - 0xD800) << 10) + (low_code - 0xDC00)
                                    self.pos += 6
                        out.append(chr(code))
                    else:
                        raise self._fail("invalid \\u escape")
                else:
                    # Unknown escape such as \d in a regex: keep it literally.
                    self._note("invalid escape kept literally")
                    out.append("\\" + esc)
                    self.pos += 2
                continue
            if ch in "\n\r\t":
                self._note("unescaped control character in string")
            out.append(ch)
            self.pos += 1


def parse_prefix(text: str, start: int = 0, *, allow_truncated: bool = False) -> tuple[Any, int, list[str]]:
    """Parse one JSON value starting at ``start``.

    Returns ``(value, end_index, repairs)``. Text after the value is ignored,
    which lets callers parse a value embedded in model output.
    """
    parser = _Parser(text, start, allow_truncated)
    parser.skip_ws()
    begin = parser.pos
    # No json.raw_decode fast path here: its error message counts newlines
    # from the start of the text, which makes repeated failures quadratic.
    try:
        value = parser.value()
    except _Truncated:
        value = _close_truncated(text, begin)
        parser._note("missing closing bracket at end of input")
        return value, len(text), parser.repairs
    except RecursionError as exc:
        raise JSONRepairError("value is nested too deeply") from exc
    return value, parser.pos, parser.repairs


def _ends_in_number(body: str) -> bool:
    # A number is made only of these characters, so the search starts where
    # the trailing run of them starts (linear, and C speed).
    tail = len(body.rstrip("0123456789.eE+-"))
    return _TRAILING_NUMBER.search(body, tail) is not None


def _close_truncated(text: str, begin: int) -> Any:
    """Re-parse text with the missing closers appended (bounded and exact)."""
    stack: list[str] = []
    # Strings are skipped whole by the regex, so only brackets reach Python.
    for m in _BRACKET_OR_STRING.finditer(text, begin):
        ch = m.group()
        if ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in "}]" and stack:
            stack.pop()
    body = text[begin:].rstrip()
    if body.endswith(","):
        body = body[:-1]
    elif _ends_in_number(body):
        # "timeout": 1 may have been "timeout": 120: a number at the very end
        # is not known to be complete.
        raise JSONRepairError("input ends inside a number")
    fixed = body + "".join(reversed(stack))
    parser = _Parser(fixed, 0, allow_truncated=False)
    value = parser.value()
    parser.skip_ws()
    if parser.pos != len(fixed):
        raise JSONRepairError("could not close truncated value")
    return value


_STRICT = json.JSONDecoder(parse_constant=_reject_constant, parse_float=_finite_float, parse_int=int_hook)


#: Tool call arguments nested deeper than this are refused (``unparsed``).
#: Real arguments are a few levels deep; the cap keeps a reply of a million
#: ``[`` from being walked in Python.
MAX_ARGUMENT_DEPTH = 10_000


def _strict_deep(text: str, start: int) -> tuple[Any, int] | None:
    """Strict JSON at ``start`` nested deeper than the C decoder allows."""
    try:
        return decode_deep(text, start, float_of=_finite_float, max_depth=MAX_ARGUMENT_DEPTH)
    except (ValueError, MemoryError):
        return None


def strict_prefix(text: str, start: int) -> tuple[Any, int] | None:
    """Strict JSON value at ``start`` (C speed), or ``None`` if it is not strict JSON.

    Only for text that holds one call: a failure's error message counts the
    line breaks before it, so it costs the length of ``text``.
    """
    try:
        return _STRICT.raw_decode(text, start)
    except RecursionError:
        return _strict_deep(text, start)
    except ValueError:
        return None


def loads(text: str, *, allow_truncated: bool = True) -> tuple[Any, list[str]]:
    """Parse ``text`` as a single JSON value, repairing common model mistakes.

    Returns ``(value, repairs)`` where ``repairs`` lists what was fixed (empty
    for strict JSON). Raises :class:`JSONRepairError` if the text cannot be
    repaired without guessing.
    """
    if not isinstance(text, str):
        raise JSONRepairError(f"expected text, got {type(text).__name__}")
    try:
        return json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float, parse_int=int_hook), []
    except JSONRepairError:
        raise
    except RecursionError:
        deep = _strict_deep(text, 0)
        if deep is not None and not text[deep[1] :].strip():
            return deep[0], []
    except ValueError:
        pass
    value, end, repairs = parse_prefix(text, 0, allow_truncated=allow_truncated)
    rest = text[end:].strip()
    if rest:
        raise JSONRepairError(f"unexpected trailing text {rest[:20]!r}")
    return value, repairs
