from helpers import TOOLS
from toolfix.schema import ToolIndex, coerce, tools_from_request, validate


def index() -> ToolIndex:
    return ToolIndex(tools_from_request({"tools": TOOLS})[0])


def test_tools_from_request_styles():
    defs, style = tools_from_request({"tools": TOOLS})
    assert style == "tools" and [d["name"] for d in defs][:2] == ["read_file", "write_file"]
    defs, style = tools_from_request({"functions": [{"name": "f", "parameters": {"type": "object"}}]})
    assert style == "functions" and defs == [{"name": "f", "parameters": {"type": "object"}}]
    assert tools_from_request({}) == ([], "")
    assert tools_from_request({"tools": []}) == ([], "")
    assert tools_from_request({"tools": ["junk", {"type": "function"}]}) == ([], "")
    # flattened tool definitions are tolerated
    assert tools_from_request({"tools": [{"name": "g"}]})[0] == [{"name": "g", "parameters": {}}]


def test_name_matching():
    idx = index()
    assert idx.resolve("read_file") == "read_file"
    assert idx.resolve(" read_file ") == "read_file"
    assert idx.resolve("Read_File") == "read_file"
    assert idx.resolve("read-file") == "read_file"
    assert idx.resolve("list_files") == "list-files"
    assert idx.resolve("readfile") is None
    assert idx.resolve("delete_all") is None
    assert idx.resolve("") is None
    assert idx.resolve(None) is None


def test_ambiguous_normalised_names_need_exact_match():
    idx = ToolIndex([{"name": "a-b"}, {"name": "a_b"}])
    assert idx.resolve("a-b") == "a-b"
    assert idx.resolve("a_b") == "a_b"
    assert idx.resolve("A_B") is None


def test_coercion():
    schema = index().schema("run_command")
    args = {
        "command": "ls",
        "timeout_seconds": "30",
        "verbose": "TRUE",
        "ratio": "0.5",
        "env": '{"A": "1"}',
        "args": '["-l", "-a"]',
    }
    value, changes = coerce(args, schema)
    assert value == {
        "command": "ls",
        "timeout_seconds": 30,
        "verbose": True,
        "ratio": 0.5,
        "env": {"A": "1"},
        "args": ["-l", "-a"],
    }
    assert len(changes) == 5


def test_coercion_leaves_ambiguous_values():
    schema = index().schema("run_command")
    value, changes = coerce({"timeout_seconds": "thirty", "verbose": "yes", "ratio": "nan", "env": "x"}, schema)
    assert value == {"timeout_seconds": "thirty", "verbose": "yes", "ratio": "nan", "env": "x"}
    assert changes == []


def test_coercion_other_directions():
    assert coerce(3.0, {"type": "integer"}) == (3, ["<root>: float -> integer"])
    assert coerce(3.5, {"type": "integer"})[0] == 3.5
    assert coerce(5, {"type": "string"})[0] == "5"
    assert coerce("null", {"type": ["integer", "null"]})[0] is None
    assert coerce("7", {"type": "number"})[0] == 7
    assert coerce(["1", "2"], {"type": "array", "items": {"type": "integer"}})[0] == [1, 2]
    assert coerce({"a": "1"}, {"type": "object", "properties": {"a": {"type": "integer"}}})[0] == {"a": 1}
    assert coerce("x", None) == ("x", [])
    assert coerce(True, {"type": "integer"})[0] is True  # bool is not an int here


def test_validation():
    schema = index().schema("run_command")
    assert validate({"command": "ls"}, schema) == []
    problems = validate({"timeout_seconds": "x"}, schema)
    assert "arguments: missing required key 'command'" in problems
    assert "timeout_seconds: expected integer, got str" in problems
    assert validate([], schema) == ["arguments: expected object, got list"]
    assert validate({"args": [1]}, {"properties": {"args": {"type": "array", "items": {"type": "string"}}}}) == [
        "args[0]: expected string, got int"
    ]
    assert validate("x", None) == []
    assert validate({"x": 1}, {"type": ["object", "null"], "required": "notalist"}) == []
