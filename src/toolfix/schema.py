"""Tool lookup, name matching and light JSON-schema coercion/validation.

Pure functions, no I/O. This is deliberately not a full JSON Schema
implementation: it understands ``type`` (string or list), ``properties``,
``required`` and ``items``, which is what agents put in tool definitions.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

from .jsonrepair import JSONRepairError, loads
from .jsontext import RawFloat, RawInt, dumps, number_from_text

__all__ = ["ToolIndex", "coerce", "tools_from_request", "validate"]


def tools_from_request(request: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    """Return ``(function_defs, api_style)`` from a chat completion request.

    ``function_defs`` is a list of ``{"name", "parameters"}`` dicts.
    ``api_style`` is ``"tools"`` for the current API, ``"functions"`` for the
    legacy ``functions`` field, or ``""`` if the request defines no tools.
    """
    defs: list[dict[str, Any]] = []
    tools = request.get("tools")
    if isinstance(tools, list) and tools:
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function") if isinstance(tool.get("function"), dict) else None
            if fn is None and isinstance(tool.get("name"), str):
                fn = tool  # tolerate a flattened tool definition
            if fn and isinstance(fn.get("name"), str):
                defs.append({"name": fn["name"], "parameters": fn.get("parameters") or {}})
        return defs, "tools" if defs else ""
    functions = request.get("functions")
    if isinstance(functions, list) and functions:
        for fn in functions:
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                defs.append({"name": fn["name"], "parameters": fn.get("parameters") or {}})
        return defs, "functions" if defs else ""
    return [], ""


def _norm(name: str) -> str:
    return name.strip().lower().replace("-", "_")


class ToolIndex:
    """Maps names a model emitted to the tool names the request defined."""

    def __init__(self, defs: list[dict[str, Any]]) -> None:
        self._schemas: dict[str, dict[str, Any]] = {}
        self._normalised: dict[str, str | None] = {}
        for d in defs:
            name = d["name"]
            params = d.get("parameters")
            self._schemas[name] = params if isinstance(params, dict) else {}
            key = _norm(name)
            # Two tools that normalise to the same key make fuzzy matching
            # ambiguous; only exact matches are accepted for them.
            if key in self._normalised and self._normalised[key] != name:
                self._normalised[key] = None
            else:
                self._normalised[key] = name

    def __bool__(self) -> bool:
        return bool(self._schemas)

    @property
    def names(self) -> list[str]:
        return list(self._schemas)

    def resolve(self, name: Any) -> str | None:
        """Return the defined tool name for ``name`` or ``None`` if unknown.

        Exact match first, then case-insensitive with ``-`` treated as ``_``.
        """
        if not isinstance(name, str) or not name.strip():
            return None
        if name in self._schemas:
            return name
        stripped = name.strip()
        if stripped in self._schemas:
            return stripped
        return self._normalised.get(_norm(name))

    def schema(self, name: str) -> dict[str, Any]:
        return self._schemas.get(name, {})


def _types(schema: dict[str, Any]) -> list[str]:
    t = schema.get("type")
    if isinstance(t, str):
        return [t]
    if isinstance(t, list):
        return [x for x in t if isinstance(x, str)]
    return []


def _matches(value: Any, t: str) -> bool:
    if t == "string":
        return isinstance(value, str)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "object":
        return isinstance(value, dict)
    if t == "array":
        return isinstance(value, list)
    if t == "null":
        return value is None
    return True  # unknown type keyword: do not judge


def _exact_int(value: float) -> int | None:
    """``value`` as an int when the number it was written as is a whole number.

    Decided on the text (``1E2`` is 100), not the float: ``12345678901234567890.5``
    and ``1e-400`` are floats with integer values but are not whole numbers.
    """
    text = value.raw if isinstance(value, RawFloat) else repr(value)
    try:
        d = Decimal(text)
    except InvalidOperation:
        return None
    if not d.is_finite() or d != d.to_integral_value():
        return None
    try:
        return int(d)
    except ValueError:  # past Python's digit limit
        return None


def _coerce_one(value: Any, t: str) -> tuple[bool, Any]:
    """Try to turn ``value`` into type ``t``. Returns ``(ok, new_value)``.

    A string becomes a number only when it is written exactly as a JSON
    number (ASCII digits; no ``+``, ``_``, leading zeros, ``NaN`` or
    ``Infinity``), and the number keeps that text.
    """
    if isinstance(value, str):
        s = value.strip()
        if t in {"integer", "number"}:
            n = number_from_text(s)
            if n is None or (t == "integer" and not isinstance(n, int)):
                return False, value
            return True, n
        if t == "boolean" and s.lower() in {"true", "false"}:
            return True, s.lower() == "true"
        if t == "null" and s.lower() in {"null", "none"}:
            return True, None
        if t in {"object", "array"} and s[:1] in "{[":
            try:
                parsed, _ = loads(s, allow_truncated=False)
            except JSONRepairError:
                return False, value
            if _matches(parsed, t):
                return True, parsed
        return False, value
    if t == "integer" and isinstance(value, float):
        n = _exact_int(value)
        return (False, value) if n is None else (True, n)
    if t == "string" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return True, value.raw if isinstance(value, (RawFloat, RawInt)) else dumps(value)
    return False, value


def coerce(value: Any, schema: Any, path: str = "") -> tuple[Any, list[str]]:
    """Coerce obvious type slips (``"3"`` -> ``3`` for an integer, etc.).

    Recurses into ``properties`` and ``items``. Returns ``(value, changes)``.
    Values that already match, or that cannot be coerced safely, are left
    alone. ``value`` itself is never modified: containers that change are
    copied (only along the changed path).
    """
    changes: list[str] = []
    if not isinstance(schema, dict):
        return value, changes
    types = _types(schema)
    if types and not any(_matches(value, t) for t in types):
        for t in types:
            ok, new = _coerce_one(value, t)
            if ok:
                changes.append(f"{path or '<root>'}: {type(value).__name__} -> {t}")
                value = new
                break
    if isinstance(value, dict):
        props = schema.get("properties")
        if isinstance(props, dict):
            copied = False
            for key in list(value):
                if key in props:
                    new, sub = coerce(value[key], props[key], f"{path}.{key}" if path else key)
                    if sub:
                        if not copied:  # never change the caller's object
                            value, copied = dict(value), True
                        value[key] = new
                        changes.extend(sub)
    elif isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, dict):
            copied = False
            for i, item in enumerate(value):
                new, sub = coerce(item, items, f"{path}[{i}]")
                if sub:
                    if not copied:
                        value, copied = list(value), True
                    value[i] = new
                    changes.extend(sub)
    return value, changes


def validate(value: Any, schema: Any, path: str = "") -> list[str]:
    """Return a list of problems (missing required keys, wrong primitive types)."""
    problems: list[str] = []
    if not isinstance(schema, dict):
        return problems
    types = _types(schema)
    where = path or "arguments"
    if types and not any(_matches(value, t) for t in types):
        problems.append(f"{where}: expected {'/'.join(types)}, got {type(value).__name__}")
        return problems
    if isinstance(value, dict):
        required = schema.get("required")
        if isinstance(required, list):
            for key in required:
                if isinstance(key, str) and key not in value:
                    problems.append(f"{where}: missing required key {key!r}")
        props = schema.get("properties")
        if isinstance(props, dict):
            for key, sub in props.items():
                if key in value:
                    problems.extend(validate(value[key], sub, f"{path}.{key}" if path else key))
    elif isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, dict):
            for i, item in enumerate(value):
                problems.extend(validate(item, items, f"{where}[{i}]"))
    return problems
