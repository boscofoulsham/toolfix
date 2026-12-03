import pytest

from toolfix.jsonrepair import JSONRepairError, loads, parse_prefix


@pytest.mark.parametrize(
    "text, expected, repair",
    [
        ('{"a": 1, "b": [1, 2,],}', {"a": 1, "b": [1, 2]}, "trailing comma"),
        ("{'path': 'a.py'}", {"path": "a.py"}, "single-quoted string"),
        ('{"ok": True, "no": False, "x": None}', {"ok": True, "no": False, "x": None}, "python literal True"),
        ('{path: "a.py", max_lines: 3}', {"path": "a.py", "max_lines": 3}, "unquoted key"),
        ('{"code": "line1\nline2\tend"}', {"code": "line1\nline2\tend"}, "unescaped control character in string"),
        ('{"re": "\\d+\\.py"}', {"re": "\\d+\\.py"}, "invalid escape kept literally"),
        ('{"a": {"b": 1}', {"a": {"b": 1}}, "missing closing bracket at end of input"),
        ('{"a": [1, "b"', {"a": [1, "b"]}, "missing closing bracket at end of input"),
        ('{"a": 1, "b": true', {"a": 1, "b": True}, "missing closing bracket at end of input"),
        ('{"a": 1,', {"a": 1}, "missing closing bracket at end of input"),
        ("{'it': 'don\\'t'}", {"it": "don't"}, "single-quoted string"),
    ],
)
def test_repairs(text, expected, repair):
    value, repairs = loads(text)
    assert value == expected
    assert repair in repairs


def test_strict_json_has_no_repairs():
    assert loads('{"a": [1, 2.5, -3e2, "x", null, true]}') == ({"a": [1, 2.5, -300.0, "x", None, True]}, [])


def test_unicode_and_surrogates():
    assert loads('{"s": "caf\\u00e9 \\ud83d\\ude00", "t": "日本"}')[0] == {"s": "café 😀", "t": "日本"}
    # lenient path (single quotes) still decodes escapes and pairs
    assert loads("{'s': '\\ud83d\\ude00 \\u00e9'}")[0] == {"s": "😀 é"}


@pytest.mark.parametrize(
    "text",
    [
        '{"a": "unterminated',  # never close a cut-off string
        '{"a": ',  # value missing
        '{"a"',  # colon missing
        "{",  # nothing after the brace
        "[1, 2",  # fine only if allowed; checked below with allow_truncated=False
        '{"a": 1} trailing',
        '{"a": undefined}',
        '{"a": 1 "b": 2}',
        "",
        '{"a": "\\u12"}',
        '{"a": "x\\',
        "@",
        '{"a": [1 2]}',
        "{1: 2}",
    ],
)
def test_refuses_to_guess(text):
    if text == "[1, 2":
        with pytest.raises(JSONRepairError):
            loads(text, allow_truncated=False)
        return
    with pytest.raises(JSONRepairError):
        loads(text)


def test_truncated_number_is_not_completed():
    # review L5: "timeout_seconds": 1 may have been 120
    for text in ('{"timeout_seconds": 1', '{"a": [1, 2', '{"r": 0.5', '{"r": 1e'):
        with pytest.raises(JSONRepairError):
            loads(text)


def test_truncation_can_be_disabled():
    with pytest.raises(JSONRepairError):
        loads('{"a": {"b": 1}', allow_truncated=False)


def test_non_string_input():
    with pytest.raises(JSONRepairError):
        loads(None)  # type: ignore[arg-type]


def test_parse_prefix_returns_end():
    text = 'xx {"a": 1} tail'
    value, end, repairs = parse_prefix(text, 2)
    assert value == {"a": 1}
    assert text[end:] == " tail"
    assert repairs == []
    value, end, repairs = parse_prefix("{'a': 1} rest", 0)
    assert value == {"a": 1} and end == 8 and repairs == ["single-quoted string"]


def test_deep_nesting_is_an_error_not_a_crash():
    with pytest.raises(JSONRepairError):
        loads("{'a': " * 5000)


def test_nested_structures():
    value, _ = loads("{'a': [{'b': (1)}]}".replace("(1)", "[1, {'c': None,},]"))
    assert value == {"a": [{"b": [1, {"c": None}]}]}
