"""JSON text in and out, keeping numbers exactly as written, at any depth.

Pure functions, no I/O. The standard ``json`` module has two habits that a
proxy which must not change what it passes on cannot keep:

* **Numbers.** ``json.loads`` turns ``12345678901234567890.123`` into a float,
  and ``json.dumps`` writes it back as ``1.2345678901234567e+19``; ``1E5``
  comes back as ``100000.0`` and ``1.50`` as ``1.5``. Here a number whose
  text would not survive that round trip is decoded as :class:`RawFloat` or
  :class:`RawInt`: it behaves as the number, and remembers its text, which
  :func:`dumps` writes back unchanged.
* **Depth.** The C decoder and encoder recurse once per nesting level, and on
  Python 3.10 and 3.11 they raise ``RecursionError`` just below 1,000 levels.
  :func:`load_json` and :func:`dumps` fall back to the iterative
  :func:`decode_deep` and :func:`_encode` then, so a deeply nested but valid
  reply is handled the same way on every Python version.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from json.decoder import scanstring
from json.encoder import encode_basestring, encode_basestring_ascii
from typing import Any

__all__ = [
    "RawFloat",
    "RawInt",
    "decode_deep",
    "dumps",
    "is_json_number",
    "load_json",
    "number_from_text",
]


class RawFloat(float):
    """A float that remembers the JSON text it was written as."""

    __slots__ = ("raw",)
    raw: str

    def __new__(cls, raw: str, value: float | None = None) -> RawFloat:
        self = super().__new__(cls, float(raw) if value is None else value)
        self.raw = raw
        return self

    def __reduce__(self) -> tuple[Any, ...]:
        return (RawFloat, (self.raw,))


class RawInt(int):
    """An int that remembers its JSON text (only ``-0`` needs this)."""

    raw: str  # ints cannot have __slots__; an instance dict is fine for this rare case

    def __new__(cls, raw: str, value: int | None = None) -> RawInt:
        self = super().__new__(cls, int(raw) if value is None else value)
        self.raw = raw
        return self

    def __reduce__(self) -> tuple[Any, ...]:
        return (RawInt, (self.raw,))


#: RFC 8259 number grammar, ASCII digits only (``re``'s ``\d`` also matches
#: Arabic-Indic and full-width digits, which are not JSON).
NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)?")
_INTEGER = re.compile(r"-?(?:0|[1-9][0-9]*)")


def is_json_number(text: str, integer: bool = False) -> bool:
    """True when ``text`` is exactly a JSON number (an integer, with ``integer``)."""
    return (_INTEGER if integer else NUMBER).fullmatch(text) is not None


def float_hook(text: str) -> float:
    """``parse_float`` for ``json``: a plain float when its repr is ``text``."""
    value = float(text)
    return value if repr(value) == text else RawFloat(text, value)


def int_hook(text: str) -> int:
    """``parse_int`` for ``json``: JSON integers have one spelling, except ``-0``."""
    value = int(text)
    return RawInt(text, value) if value == 0 and text[0] == "-" else value


def number_from_text(text: str, finite: bool = True) -> int | float | None:
    """The number ``text`` spells as JSON, keeping its text; ``None`` if it is not
    one (or, with ``finite``, if it overflows to infinity)."""
    m = NUMBER.fullmatch(text)
    if m is None:
        return None
    try:
        if m.group(1) is None and m.group(2) is None:
            return int_hook(text)
        value = float_hook(text)
    except ValueError:  # an integer past Python's digit limit
        return None
    if finite and not math.isfinite(value):
        return None
    return value


def load_json(raw: bytes | str) -> Any:
    """``json.loads`` with numbers kept as written and no depth limit.

    Accepts what ``json.loads`` accepts (including ``NaN``/``Infinity``, which
    some servers send); raises ``ValueError`` otherwise.
    """
    try:
        return json.loads(raw, parse_float=float_hook, parse_int=int_hook)
    except RecursionError:
        pass
    text = raw if isinstance(raw, str) else bytes(raw).decode(json.detect_encoding(raw), "surrogatepass")
    if text.startswith("﻿"):
        raise ValueError("Unexpected UTF-8 BOM")
    value, end = decode_deep(text, _skip_ws(text, 0), constants=True)
    if _skip_ws(text, end) != len(text):
        raise ValueError(f"Extra data at position {end}")
    return value


_WS = " \t\n\r"
#: deepest nesting decoded (no model or server writes anything close to this)
MAX_DEPTH = 100_000
_CONSTANTS = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}
_LITERALS = {"true": True, "false": False, "null": None}


def _skip_ws(text: str, i: int) -> int:
    n = len(text)
    while i < n and text[i] in _WS:
        i += 1
    return i


def decode_deep(
    text: str,
    start: int,
    *,
    constants: bool = False,
    float_of: Callable[[str], float] = float_hook,
    max_depth: int = MAX_DEPTH,
) -> tuple[Any, int]:
    """Decode one JSON value at ``start`` without recursion; return ``(value, end)``.

    Strict JSON (what ``json.JSONDecoder.raw_decode`` accepts), plus ``NaN``
    and ``Infinity`` when ``constants`` is set. Only used after the C decoder
    gave up on depth, so plain Python speed is fine. Nesting deeper than
    ``max_depth`` raises ``ValueError`` at once, so a run of a million ``[``
    fails fast instead of being walked to its end.
    """
    n = len(text)
    i = start
    # each entry: [container, key of the value being read (objects only)]
    stack: list[list[Any]] = []
    while True:
        # -- read one value at i (or open a container) ---------------------
        if i >= n:
            raise ValueError(f"Expecting value at position {i}")
        ch = text[i]
        value: Any
        if ch == "{":
            i = _skip_ws(text, i + 1)
            if i < n and text[i] == "}":
                value, i = {}, i + 1
            else:
                if len(stack) >= max_depth:
                    raise ValueError(f"nested more than {max_depth} levels deep")
                key, i = _read_key(text, i)
                stack.append([{}, key])
                continue
        elif ch == "[":
            i = _skip_ws(text, i + 1)
            if i < n and text[i] == "]":
                value, i = [], i + 1
            else:
                if len(stack) >= max_depth:
                    raise ValueError(f"nested more than {max_depth} levels deep")
                stack.append([[], None])
                continue
        elif ch == '"':
            value, i = scanstring(text, i + 1, True)
        else:
            m = NUMBER.match(text, i)
            word = next((w for w in (*_LITERALS, *_CONSTANTS) if text.startswith(w, i)), None)
            if word is not None and (word in _LITERALS or constants):
                value = _LITERALS[word] if word in _LITERALS else _CONSTANTS[word]
                i += len(word)
            elif m is not None:
                raw = m.group()
                value = int_hook(raw) if m.group(1) is None and m.group(2) is None else float_of(raw)
                i = m.end()
            else:
                raise ValueError(f"Expecting value at position {i}")
        # -- attach it, closing every container that ends here -------------
        while True:
            if not stack:
                return value, i
            frame = stack[-1]
            container = frame[0]
            if isinstance(container, dict):
                container[frame[1]] = value
            else:
                container.append(value)
            i = _skip_ws(text, i)
            if i < n and text[i] == ",":
                i = _skip_ws(text, i + 1)
                if isinstance(container, dict):
                    frame[1], i = _read_key(text, i)
                break
            closer = "}" if isinstance(container, dict) else "]"
            if i < n and text[i] == closer:
                stack.pop()
                value, i = container, i + 1
                continue
            raise ValueError(f"Expecting ',' delimiter at position {i}")


def _read_key(text: str, i: int) -> tuple[str, int]:
    if i >= len(text) or text[i] != '"':
        raise ValueError(f"Expecting property name enclosed in double quotes at position {i}")
    key, i = scanstring(text, i + 1, True)
    i = _skip_ws(text, i)
    if i >= len(text) or text[i] != ":":
        raise ValueError(f"Expecting ':' delimiter at position {i}")
    return key, _skip_ws(text, i + 1)


def _has_raw(obj: Any) -> bool:
    stack = [obj]
    while stack:
        o = stack.pop()
        if isinstance(o, (RawFloat, RawInt)):
            return True
        if isinstance(o, dict):
            stack.extend(o.values())
        elif isinstance(o, (list, tuple)):
            stack.extend(o)
    return False


def dumps(obj: Any, *, ensure_ascii: bool = False, indent: int | None = None) -> str:
    """``json.dumps`` that writes :class:`RawFloat`/:class:`RawInt` as their
    original text and has no depth limit. Same separators as ``json.dumps``."""
    if not _has_raw(obj):
        try:
            return json.dumps(obj, ensure_ascii=ensure_ascii, indent=indent)
        except RecursionError:
            pass
    return _encode(obj, ensure_ascii, indent)


_END = object()


def _scalar(o: Any, enc: Callable[[str], str]) -> str:
    if isinstance(o, str):
        return enc(o)
    if o is None:
        return "null"
    if o is True:
        return "true"
    if o is False:
        return "false"
    if isinstance(o, (RawFloat, RawInt)):
        return o.raw
    if isinstance(o, int):
        return int.__repr__(o)
    if isinstance(o, float):
        return json.dumps(float(o))  # repr, or NaN / Infinity like json.dumps
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _key(k: Any, enc: Callable[[str], str]) -> str:
    if isinstance(k, str):
        return enc(k)
    if isinstance(k, (bool, int, float)) or k is None:
        return enc(_scalar(k, str))
    raise TypeError(f"keys must be str, int, float, bool or None, not {type(k).__name__}")


def _encode(obj: Any, ensure_ascii: bool, indent: int | None) -> str:
    """Iterative encoder, byte-identical to ``json.dumps`` for plain values."""
    enc = encode_basestring_ascii if ensure_ascii else encode_basestring
    pad = None if indent is None else " " * indent
    out: list[str] = []
    # each frame: [iterator, is_object, closer, first]
    stack: list[list[Any]] = []

    def emit(o: Any) -> None:
        if isinstance(o, dict):
            if not o:
                out.append("{}")
            else:
                out.append("{")
                stack.append([iter(o.items()), True, "}", True])
        elif isinstance(o, (list, tuple)):
            if not o:
                out.append("[]")
            else:
                out.append("[")
                stack.append([iter(o), False, "]", True])
        else:
            out.append(_scalar(o, enc))

    emit(obj)
    while stack:
        frame = stack[-1]
        depth = len(stack)
        item = next(frame[0], _END)
        if item is _END:
            stack.pop()
            if pad is not None:
                out.append("\n" + pad * (depth - 1))
            out.append(frame[2])
            continue
        if frame[3]:
            frame[3] = False
            if pad is not None:
                out.append("\n" + pad * depth)
        else:
            out.append(",\n" + pad * depth if pad is not None else ", ")
        if frame[1]:
            k, v = item
            out.append(_key(k, enc))
            out.append(": ")
            emit(v)
        else:
            emit(item)
    return "".join(out)
