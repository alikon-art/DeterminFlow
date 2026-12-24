"""Characterization tests for read_file, write_to_file, and list_code_definitions."""
from __future__ import annotations

import pytest

from src.tools import coding_tools
from tests.coding_file_tools_fixture import (  # noqa: F401
    anyio_backend,
    coding_workspace,
    execution_backend,
    parse_tool_json,
    shutdown_execution_subprocess,
    use_coding_config,
)

pytestmark = pytest.mark.anyio

SAMPLE = b"a\nb\nc\nd\n"
FULL = "     1:a\n     2:b\n     3:c\n     4:d"


def _sample(workspace, name="lines.txt"):
    (workspace / name).write_bytes(SAMPLE)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, {"content": FULL, "total_lines": 4}),
        ({"offset": 0, "limit": 0}, {"content": FULL, "total_lines": 4}),
        (
            {"offset": 0, "limit": 2},
            {"content": "     1:a\n     2:b", "total_lines": 4, "showing": "lines 1-2"},
        ),
        (
            {"offset": 1, "limit": 0},
            {"content": "     2:b\n     3:c\n     4:d", "total_lines": 4, "showing": "lines 2-4"},
        ),
        (
            {"offset": 1, "limit": 1},
            {"content": "     2:b", "total_lines": 4, "showing": "lines 2-2"},
        ),
        (
            {"offset": 1, "limit": 100},
            {"content": "     2:b\n     3:c\n     4:d", "total_lines": 4, "showing": "lines 2-4"},
        ),
        (
            {"offset": 3, "limit": 5},
            {"content": "     4:d", "total_lines": 4, "showing": "lines 4-4"},
        ),
    ],
)
async def test_read_file_offset_and_limit(coding_workspace, kwargs, expected):
    _sample(coding_workspace)
    payload = parse_tool_json(await coding_tools._read_file("lines.txt", **kwargs))
    assert payload == expected


# Characterization: current behavior, possibly unintended
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {"offset": 4, "limit": 0},
            {"content": "", "total_lines": 4, "showing": "lines 5-4"},
        ),
        (
            {"offset": 10, "limit": 0},
            {"content": "", "total_lines": 4, "showing": "lines 11-4"},
        ),
        (
            {"offset": 10, "limit": 3},
            {"content": "", "total_lines": 4, "showing": "lines 11-4"},
        ),
    ],
)
async def test_read_file_offset_past_end_inverts_showing_range(coding_workspace, kwargs, expected):
    _sample(coding_workspace)
    payload = parse_tool_json(await coding_tools._read_file("lines.txt", **kwargs))
    assert payload == expected


# Characterization: current behavior, possibly unintended
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"offset": -1, "limit": 0}, {"content": FULL, "total_lines": 4}),
        ({"offset": 0, "limit": -1}, {"content": FULL, "total_lines": 4}),
        (
            {"offset": -5, "limit": 2},
            {"content": "     1:a\n     2:b", "total_lines": 4, "showing": "lines 1-2"},
        ),
        (
            {"offset": 2, "limit": -3},
            {"content": "     3:c\n     4:d", "total_lines": 4, "showing": "lines 3-4"},
        ),
    ],
)
async def test_read_file_negative_offset_and_limit(coding_workspace, kwargs, expected):
    _sample(coding_workspace)
    payload = parse_tool_json(await coding_tools._read_file("lines.txt", **kwargs))
    assert payload == expected


async def test_read_file_line_number_width(coding_workspace):
    text = "".join(f"L{index}\n" for index in range(1, 13))
    (coding_workspace / "wide.txt").write_bytes(text.encode("utf-8"))
    payload = parse_tool_json(await coding_tools._read_file("wide.txt", offset=9, limit=2))
    assert payload == {
        "content": "    10:L10\n    11:L11",
        "total_lines": 12,
        "showing": "lines 10-11",
    }


async def test_read_file_strips_trailing_whitespace_and_keeps_leading(coding_workspace):
    (coding_workspace / "space.txt").write_bytes(b"  keep  \nbeta\t\n")
    payload = parse_tool_json(await coding_tools._read_file("space.txt"))
    assert payload == {"content": "     1:  keep\n     2:beta", "total_lines": 2}


async def test_read_file_empty(coding_workspace):
    (coding_workspace / "empty.txt").write_bytes(b"")
    payload = parse_tool_json(await coding_tools._read_file("empty.txt"))
    assert payload == {"content": "", "total_lines": 0}


async def test_read_file_only_newline(coding_workspace):
    (coding_workspace / "nl.txt").write_bytes(b"\n")
    payload = parse_tool_json(await coding_tools._read_file("nl.txt"))
    assert payload == {"content": "     1:", "total_lines": 1}


async def test_read_file_without_trailing_newline(coding_workspace):
    (coding_workspace / "plain.txt").write_bytes(b"abc")
    payload = parse_tool_json(await coding_tools._read_file("plain.txt"))
    assert payload == {"content": "     1:abc", "total_lines": 1}


async def test_read_file_crlf(coding_workspace):
    target = coding_workspace / "crlf.txt"
    target.write_bytes(b"one\r\ntwo\r\n")
    payload = parse_tool_json(await coding_tools._read_file("crlf.txt"))
    assert payload == {"content": "     1:one\n     2:two", "total_lines": 2}
    assert target.read_bytes() == b"one\r\ntwo\r\n"


async def test_read_file_unicode_is_not_escaped(coding_workspace):
    (coding_workspace / "zh.txt").write_bytes("你好\n".encode("utf-8"))
    raw = await coding_tools._read_file("zh.txt")
    assert "你好" in raw
    assert "\\u" not in raw
    assert parse_tool_json(raw) == {"content": "     1:你好", "total_lines": 1}


async def test_read_file_replaces_invalid_utf8(coding_workspace):
    (coding_workspace / "latin.txt").write_bytes(b"caf\xe9\n")
    payload = parse_tool_json(await coding_tools._read_file("latin.txt"))
    assert payload == {"content": "     1:caf\ufffd", "total_lines": 1}


async def test_read_file_rejects_null_in_first_chunk(coding_workspace):
    (coding_workspace / "nul.txt").write_bytes(b"hello\x00world\n")
    payload = parse_tool_json(await coding_tools._read_file("nul.txt"))
    assert payload == {"error": "二进制文件不支持读取: nul.txt"}


async def test_read_file_rejects_null_at_last_byte_of_first_chunk(coding_workspace):
    (coding_workspace / "edge.txt").write_bytes(b"A" * 8191 + b"\x00")
    payload = parse_tool_json(await coding_tools._read_file("edge.txt"))
    assert payload == {"error": "二进制文件不支持读取: edge.txt"}


# Characterization: current behavior, possibly unintended
async def test_read_file_accepts_null_after_first_chunk(coding_workspace):
    body = b"A" * 8192 + b"\x00Z"
    (coding_workspace / "late.txt").write_bytes(body)
    payload = parse_tool_json(await coding_tools._read_file("late.txt"))
    assert payload == {"content": "     1:" + body.decode("utf-8"), "total_lines": 1}


async def test_read_file_missing(coding_workspace):
    payload = parse_tool_json(await coding_tools._read_file("missing.txt"))
    assert payload == {"error": "文件不存在: missing.txt"}


async def test_read_file_directory(coding_workspace):
    (coding_workspace / "adir").mkdir()
    payload = parse_tool_json(await coding_tools._read_file("adir"))
    assert payload == {"error": "不是文件: adir"}


async def test_read_file_size_equal_to_limit_is_allowed(coding_workspace, monkeypatch):
    blob = b"1234"
    use_coding_config(monkeypatch, max_file_size=len(blob))
    (coding_workspace / "exact.txt").write_bytes(blob)
    payload = parse_tool_json(await coding_tools._read_file("exact.txt"))
    assert payload == {"content": "     1:1234", "total_lines": 1}


async def test_read_file_size_over_limit(coding_workspace, monkeypatch):
    blob = b"12345"
    use_coding_config(monkeypatch, max_file_size=4)
    (coding_workspace / "big.txt").write_bytes(blob)
    payload = parse_tool_json(await coding_tools._read_file("big.txt"))
    assert payload == {"error": "文件大小 5 bytes 超过限制 4 bytes"}
    assert (coding_workspace / "big.txt").read_bytes() == blob


async def test_write_to_file_creates_nested_parents(coding_workspace):
    payload = parse_tool_json(await coding_tools._write_to_file("out/nested/a.txt", "你好\n"))
    target = coding_workspace / "out" / "nested" / "a.txt"
    assert payload == {"message": "文件已写入: out/nested/a.txt", "bytes_written": 7}
    assert target.read_bytes() == "你好\n".encode("utf-8")


async def test_write_to_file_overwrites(coding_workspace):
    target = coding_workspace / "a.txt"
    target.write_bytes(b"old-bytes\n")
    payload = parse_tool_json(await coding_tools._write_to_file("a.txt", "x"))
    assert payload == {"message": "文件已写入: a.txt", "bytes_written": 1}
    assert target.read_bytes() == b"x"


async def test_write_to_file_empty_content(coding_workspace):
    payload = parse_tool_json(await coding_tools._write_to_file("empty.txt", ""))
    assert payload == {"message": "文件已写入: empty.txt", "bytes_written": 0}
    assert (coding_workspace / "empty.txt").read_bytes() == b""


async def test_write_to_file_preserves_crlf_in_content(coding_workspace):
    payload = parse_tool_json(await coding_tools._write_to_file("crlf.txt", "a\r\nb\n"))
    assert payload == {"message": "文件已写入: crlf.txt", "bytes_written": 5}
    assert (coding_workspace / "crlf.txt").read_bytes() == b"a\r\nb\n"


# Characterization: current behavior, possibly unintended
async def test_write_to_file_ignores_max_file_size(coding_workspace, monkeypatch):
    use_coding_config(monkeypatch, max_file_size=4)
    payload = parse_tool_json(await coding_tools._write_to_file("big.txt", "12345"))
    assert payload == {"message": "文件已写入: big.txt", "bytes_written": 5}
    assert (coding_workspace / "big.txt").read_bytes() == b"12345"


async def test_write_to_file_directory(coding_workspace):
    target = coding_workspace / "adir"
    target.mkdir()
    payload = parse_tool_json(await coding_tools._write_to_file("adir", "z"))
    resolved = str(target.resolve())
    assert payload == {"error": f"写入文件失败: [Errno 21] Is a directory: '{resolved}'"}


async def test_write_to_file_parent_is_file(coding_workspace):
    parent = coding_workspace / "plain.txt"
    parent.write_bytes(b"abc")
    payload = parse_tool_json(await coding_tools._write_to_file("plain.txt/child", "z"))
    resolved = str(parent.resolve())
    assert payload == {"error": f"写入文件失败: [Errno 17] File exists: '{resolved}'"}
    assert parent.read_bytes() == b"abc"


def _definition_file(workspace, name, source):
    path = workspace / name
    path.parent.mkdir(parents=True, exist_ok=True)
    text = source if source.endswith("\n") else source + "\n"
    path.write_bytes(text.encode("utf-8"))


async def _definitions(path):
    return parse_tool_json(await coding_tools._list_code_definitions(path))


# Characterization: current behavior, possibly unintended
async def test_list_code_definitions_python_is_top_level_only(coding_workspace):
    _definition_file(
        coding_workspace,
        "pkg/mod.py",
        "def top():\n    pass\n\nasync def atop():\n    pass\n\nclass Box:\n    def method(self):\n        pass\n",
    )
    payload = await _definitions("pkg/mod.py")
    assert payload == {
        "file": "pkg/mod.py",
        "definitions": [
            {"line": 1, "kind": "function", "name": "top", "text": "def top():"},
            {"line": 4, "kind": "function", "name": "atop", "text": "async def atop():"},
            {"line": 7, "kind": "class", "name": "Box", "text": "class Box:"},
        ],
        "total": 3,
    }


async def test_list_code_definitions_python_suffix_is_case_insensitive(coding_workspace):
    _definition_file(coding_workspace, "Defs.PY", "def Upper():\n    pass\n")
    payload = await _definitions("Defs.PY")
    assert payload == {
        "file": "Defs.PY",
        "definitions": [{"line": 1, "kind": "function", "name": "Upper", "text": "def Upper():"}],
        "total": 1,
    }


async def test_list_code_definitions_typescript(coding_workspace):
    source = "\n".join([
        "export async function ef() {}",
        "function f() {}",
        "export class C {}",
        "export const arrow = (x) => x",
        "export const af = async function() {}",
        "export interface I {}",
        "export type T = string",
        "export enum E { A }",
        "const notfn = 1",
        "  function indented() {}",
    ]) + "\n"
    _definition_file(coding_workspace, "d.ts", source)
    payload = await _definitions("d.ts")
    assert payload == {
        "file": "d.ts",
        "total": 9,
        "definitions": [
            {"line": 1, "kind": "function", "name": "ef", "text": "export async function ef() {}"},
            {"line": 2, "kind": "function", "name": "f", "text": "function f() {}"},
            {"line": 3, "kind": "class", "name": "C", "text": "export class C {}"},
            {"line": 4, "kind": "function", "name": "arrow", "text": "export const arrow = (x) => x"},
            {"line": 5, "kind": "function", "name": "af", "text": "export const af = async function() {}"},
            {"line": 6, "kind": "interface", "name": "I", "text": "export interface I {}"},
            {"line": 7, "kind": "type", "name": "T", "text": "export type T = string"},
            {"line": 8, "kind": "enum", "name": "E", "text": "export enum E { A }"},
            {"line": 10, "kind": "function", "name": "indented", "text": "  function indented() {}"},
        ],
    }


@pytest.mark.parametrize("name", ["sample.js", "sample.jsx", "sample.tsx", "sample.mjs"])
async def test_list_code_definitions_javascript_suffixes(coding_workspace, name):
    _definition_file(coding_workspace, name, "function f() {\n}\n")
    payload = await _definitions(name)
    assert payload == {
        "file": name,
        "definitions": [{"line": 1, "kind": "function", "name": "f", "text": "function f() {"}],
        "total": 1,
    }


async def test_list_code_definitions_go(coding_workspace):
    source = "func Plain() {}\nfunc (r *Recv) Method() {}\ntype S struct {\n}\ntype I interface {\n}\n"
    _definition_file(coding_workspace, "d.go", source)
    payload = await _definitions("d.go")
    assert payload == {
        "file": "d.go",
        "total": 4,
        "definitions": [
            {"line": 1, "kind": "function", "name": "Plain", "text": "func Plain() {}"},
            {"line": 2, "kind": "function", "name": "Method", "text": "func (r *Recv) Method() {}"},
            {"line": 3, "kind": "struct", "name": "S", "text": "type S struct {"},
            {"line": 5, "kind": "interface", "name": "I", "text": "type I interface {"},
        ],
    }


async def test_list_code_definitions_rust(coding_workspace):
    source = (
        "pub fn pf() {}\nfn privf() {}\npub struct PS {}\nstruct S {}\n"
        "pub enum PE {}\npub trait PT {}\nimpl Foo {\n}\n"
    )
    _definition_file(coding_workspace, "d.rs", source)
    payload = await _definitions("d.rs")
    assert payload == {
        "file": "d.rs",
        "total": 7,
        "definitions": [
            {"line": 1, "kind": "function", "name": "pf", "text": "pub fn pf() {}"},
            {"line": 2, "kind": "function", "name": "privf", "text": "fn privf() {}"},
            {"line": 3, "kind": "struct", "name": "PS", "text": "pub struct PS {}"},
            {"line": 4, "kind": "struct", "name": "S", "text": "struct S {}"},
            {"line": 5, "kind": "enum", "name": "PE", "text": "pub enum PE {}"},
            {"line": 6, "kind": "trait", "name": "PT", "text": "pub trait PT {}"},
            {"line": 7, "kind": "impl", "name": "Foo", "text": "impl Foo {"},
        ],
    }


async def test_list_code_definitions_java(coding_workspace):
    source = (
        "public class Hello {\n"
        "    public static void main(String[] args) {\n"
        "    }\n"
        "    private int bar(int x) {\n"
        "        return x;\n"
        "    }\n"
        "}\n"
        "interface Api {\n"
        "}\n"
    )
    _definition_file(coding_workspace, "d.java", source)
    payload = await _definitions("d.java")
    assert payload == {
        "file": "d.java",
        "total": 4,
        "definitions": [
            {"line": 1, "kind": "class", "name": "Hello", "text": "public class Hello {"},
            {"line": 2, "kind": "method", "name": "main", "text": "    public static void main(String[] args) {"},
            {"line": 4, "kind": "method", "name": "bar", "text": "    private int bar(int x) {"},
            {"line": 8, "kind": "interface", "name": "Api", "text": "interface Api {"},
        ],
    }


async def test_list_code_definitions_kotlin(coding_workspace):
    _definition_file(coding_workspace, "d.kt", "class K {}\nfun kfun() {}\n")
    payload = await _definitions("d.kt")
    assert payload == {
        "file": "d.kt",
        "total": 2,
        "definitions": [
            {"line": 1, "kind": "class", "name": "K", "text": "class K {}"},
            {"line": 2, "kind": "method", "name": "kfun", "text": "fun kfun() {}"},
        ],
    }


async def test_list_code_definitions_c(coding_workspace):
    source = (
        "static inline int add(int a, int b) {\n"
        "    return a + b;\n"
        "}\n"
        "struct Point {\n"
        "    int x;\n"
        "};\n"
        "typedef struct Named {\n"
        "    int y;\n"
        "};\n"
        "class Cpp {};\n"
        "namespace ns {\n"
        "}\n"
    )
    _definition_file(coding_workspace, "d.c", source)
    payload = await _definitions("d.c")
    assert payload == {
        "file": "d.c",
        "total": 5,
        "definitions": [
            {"line": 1, "kind": "function", "name": "add", "text": "static inline int add(int a, int b) {"},
            {"line": 4, "kind": "struct", "name": "Point", "text": "struct Point {"},
            {"line": 7, "kind": "struct", "name": "Named", "text": "typedef struct Named {"},
            {"line": 10, "kind": "class", "name": "Cpp", "text": "class Cpp {};"},
            {"line": 11, "kind": "namespace", "name": "ns", "text": "namespace ns {"},
        ],
    }


async def test_list_code_definitions_cpp(coding_workspace):
    _definition_file(coding_workspace, "d.cpp", "int main() {\n    return 0;\n}\n")
    payload = await _definitions("d.cpp")
    assert payload == {
        "file": "d.cpp",
        "definitions": [{"line": 1, "kind": "function", "name": "main", "text": "int main() {"}],
        "total": 1,
    }


@pytest.mark.parametrize("name", ["sample.h", "sample.hpp", "sample.cc"])
async def test_list_code_definitions_c_family_suffixes(coding_workspace, name):
    _definition_file(coding_workspace, name, "int add(int a) {\n}\n")
    payload = await _definitions(name)
    assert payload == {
        "file": name,
        "definitions": [{"line": 1, "kind": "function", "name": "add", "text": "int add(int a) {"}],
        "total": 1,
    }


async def test_list_code_definitions_unsupported_suffix(coding_workspace):
    _definition_file(coding_workspace, "d.txt", "def not_really():\n")
    payload = await _definitions("d.txt")
    assert payload == {"file": "d.txt", "definitions": [], "total": 0}


async def test_list_code_definitions_missing_file(coding_workspace):
    payload = await _definitions("missing.py")
    assert payload == {"error": "文件不存在: missing.py"}


async def test_list_code_definitions_directory(coding_workspace):
    target = coding_workspace / "sub"
    target.mkdir()
    payload = await _definitions("sub")
    resolved = str(target.resolve())
    assert payload == {"error": f"解析代码定义失败: [Errno 21] Is a directory: '{resolved}'"}


# Characterization: current behavior, possibly unintended
async def test_list_code_definitions_directory_skips_size_limit(coding_workspace, monkeypatch):
    use_coding_config(monkeypatch, max_file_size=1)
    target = coding_workspace / "sub"
    target.mkdir()
    payload = await _definitions("sub")
    resolved = str(target.resolve())
    assert payload == {"error": f"解析代码定义失败: [Errno 21] Is a directory: '{resolved}'"}


async def test_list_code_definitions_over_size_limit(coding_workspace, monkeypatch):
    blob = b"def a():\n    pass\n"
    use_coding_config(monkeypatch, max_file_size=len(blob) - 1)
    (coding_workspace / "big.py").write_bytes(blob)
    payload = await _definitions("big.py")
    assert payload == {
        "error": f"文件大小 {len(blob)} bytes 超过限制 {len(blob) - 1} bytes"
    }


async def test_list_code_definitions_truncates_text_to_200_characters(coding_workspace):
    name = "n" * 250
    line = f"def {name}():"
    _definition_file(coding_workspace, "longdef.py", line + "\n")
    payload = await _definitions("longdef.py")
    assert payload == {
        "file": "longdef.py",
        "total": 1,
        "definitions": [{
            "line": 1,
            "kind": "function",
            "name": name,
            "text": line[:200],
        }],
    }
    assert len(payload["definitions"][0]["text"]) == 200


async def test_list_code_definitions_echoes_dot_slash_path(coding_workspace):
    _definition_file(coding_workspace, "defs.py", "def top():\n    pass\n")
    payload = await _definitions("./defs.py")
    assert payload["file"] == "./defs.py"
    assert payload["definitions"][0]["name"] == "top"
