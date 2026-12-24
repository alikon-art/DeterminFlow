"""Path checks for the eight coding file tools, asserted through their entries."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from src.tools import coding_tools
from tests.coding_file_tools_fixture import (  # noqa: F401
    anyio_backend,
    coding_workspace,
    execution_backend,
    parse_tool_json,
    search_replace_block,
    shutdown_execution_subprocess,
    use_coding_config,
)

pytestmark = pytest.mark.anyio

PATH_TOOLS = [
    "read_file",
    "write_to_file",
    "replace_in_file",
    "apply_diff",
    "search_files",
    "search_file",
    "list_files",
    "list_code_definitions",
]

READ_LIST_WRITE = ["read_file", "write_to_file", "list_files"]

SENSITIVE_PATHS = [
    "/proc/cpuinfo",
    "/sys/kernel",
    "/dev/null",
    "/boot/vmlinuz",
    "/root/secret",
]


async def _invoke(tool: str, path: str, content: str = "nope\n") -> str:
    if tool == "read_file":
        return await coding_tools._read_file(path)
    if tool == "write_to_file":
        return await coding_tools._write_to_file(path, content)
    if tool == "replace_in_file":
        return await coding_tools._replace_in_file(path, "safe", content)
    if tool == "apply_diff":
        block = search_replace_block("safe", content.rstrip("\n"))
        return await coding_tools._apply_diff(path, block)
    if tool == "search_files":
        return await coding_tools._search_files(path, "safe")
    if tool == "search_file":
        return await coding_tools._search_file(path, "*.txt")
    if tool == "list_files":
        return await coding_tools._list_files(path)
    if tool == "list_code_definitions":
        return await coding_tools._list_code_definitions(path)
    raise AssertionError(tool)


def _sensitive_error(path: str) -> dict:
    resolved = str(Path(path).resolve())
    return {"error": f"沙箱关闭时仍禁止访问系统敏感路径: {resolved}"}


@pytest.mark.parametrize("coding_workspace", [{"workspace": False}], indirect=True)
@pytest.mark.parametrize("tool", PATH_TOOLS)
async def test_tool_without_workspace_path(coding_workspace, tool):
    payload = parse_tool_json(await _invoke(tool, "a.txt"))
    assert payload == {"error": "未配置 workspace 路径"}


@pytest.mark.parametrize("coding_workspace", [{"missing": True}], indirect=True)
@pytest.mark.parametrize("tool", PATH_TOOLS)
async def test_tool_missing_workspace_directory(coding_workspace, tool):
    payload = parse_tool_json(await _invoke(tool, "a.txt"))
    assert payload == {"error": f"Workspace 路径不存在: {coding_workspace.resolve()}"}


async def test_read_file_relative_path(coding_workspace):
    (coding_workspace / "a.txt").write_bytes(b"hello\n")
    payload = parse_tool_json(await coding_tools._read_file("a.txt"))
    assert payload == {"content": "     1:hello", "total_lines": 1}


async def test_read_file_relative_subdirectory(coding_workspace):
    target = coding_workspace / "sub" / "a.txt"
    target.parent.mkdir()
    target.write_bytes(b"hello\n")
    payload = parse_tool_json(await coding_tools._read_file("sub/a.txt"))
    assert payload == {"content": "     1:hello", "total_lines": 1}


async def test_write_to_file_relative_path(coding_workspace):
    payload = parse_tool_json(await coding_tools._write_to_file("a.txt", "hello\n"))
    assert payload == {"message": "文件已写入: a.txt", "bytes_written": 6}
    assert (coding_workspace / "a.txt").read_bytes() == b"hello\n"


async def test_list_files_relative_path(coding_workspace):
    (coding_workspace / "a.txt").write_bytes(b"hello\n")
    payload = parse_tool_json(await coding_tools._list_files("."))
    assert payload == {"entries": ["a.txt"], "total": 1, "truncated": False}


async def test_read_file_absolute_outside_workspace_when_sandbox_off(coding_workspace, monkeypatch):
    use_coding_config(monkeypatch, sandbox=False)
    outside = coding_workspace.parent / "outside.txt"
    outside.write_bytes(b"alpha\nbeta\n")
    payload = parse_tool_json(await coding_tools._read_file(str(outside)))
    assert payload == {"content": "     1:alpha\n     2:beta", "total_lines": 2}


async def test_write_to_file_absolute_outside_workspace_when_sandbox_off(coding_workspace, monkeypatch):
    use_coding_config(monkeypatch, sandbox=False)
    outside = coding_workspace.parent / "written.txt"
    payload = parse_tool_json(await coding_tools._write_to_file(str(outside), "out\n"))
    assert payload == {"message": f"文件已写入: {outside}", "bytes_written": 4}
    assert outside.read_bytes() == b"out\n"


async def test_list_files_absolute_outside_workspace_when_sandbox_off(coding_workspace, monkeypatch):
    use_coding_config(monkeypatch, sandbox=False)
    outside = coding_workspace.parent / "outside"
    (outside / "sub").mkdir(parents=True)
    (outside / "o.txt").write_bytes(b"o\n")
    (outside / "sub" / "p.txt").write_bytes(b"p\n")
    payload = parse_tool_json(await coding_tools._list_files(str(outside)))
    base = outside.resolve()
    assert payload == {
        "entries": [
            str(base / "sub") + "/",
            str(base / "o.txt"),
            str(base / "sub" / "p.txt"),
        ],
        "total": 3,
        "truncated": False,
    }


async def test_read_file_parent_relative_when_sandbox_off(coding_workspace, monkeypatch):
    use_coding_config(monkeypatch, sandbox=False)
    outside = coding_workspace.parent / "from-dotdot.txt"
    outside.write_bytes(b"alpha\n")
    payload = parse_tool_json(await coding_tools._read_file("../from-dotdot.txt"))
    assert payload == {"content": "     1:alpha", "total_lines": 1}


async def test_write_to_file_parent_relative_when_sandbox_off(coding_workspace, monkeypatch):
    use_coding_config(monkeypatch, sandbox=False)
    payload = parse_tool_json(
        await coding_tools._write_to_file("../from-dotdot-write.txt", "out\n")
    )
    outside = coding_workspace.parent / "from-dotdot-write.txt"
    assert payload == {
        "message": "文件已写入: ../from-dotdot-write.txt",
        "bytes_written": 4,
    }
    assert outside.read_bytes() == b"out\n"


async def test_list_files_parent_directory_when_sandbox_off(coding_workspace, monkeypatch):
    use_coding_config(monkeypatch, sandbox=False)
    payload = parse_tool_json(await coding_tools._list_files(".."))
    assert payload == {"entries": ["./"], "total": 1, "truncated": False}


@pytest.mark.parametrize("path", SENSITIVE_PATHS)
async def test_read_file_rejects_sensitive_path_when_sandbox_off(coding_workspace, monkeypatch, path):
    use_coding_config(monkeypatch, sandbox=False)
    payload = parse_tool_json(await coding_tools._read_file(path))
    assert payload == _sensitive_error(path)


# Characterization: current behavior, possibly unintended
async def test_read_file_etc_passwd_sensitive_check_follows_symlinks(coding_workspace, monkeypatch):
    use_coding_config(monkeypatch, sandbox=False)
    payload = parse_tool_json(await coding_tools._read_file("/etc/passwd"))
    if sys.platform == "darwin":
        assert set(payload) == {"content", "total_lines"}
        assert payload["total_lines"] > 0
        assert "root:" in payload["content"] or "nobody:" in payload["content"]
    else:
        assert payload == _sensitive_error("/etc/passwd")


async def test_write_to_file_rejects_sensitive_path_when_sandbox_off(coding_workspace, monkeypatch):
    use_coding_config(monkeypatch, sandbox=False)
    payload = parse_tool_json(await coding_tools._write_to_file("/proc/cpuinfo", "x\n"))
    assert payload == _sensitive_error("/proc/cpuinfo")


async def test_list_files_rejects_sensitive_path_when_sandbox_off(coding_workspace, monkeypatch):
    use_coding_config(monkeypatch, sandbox=False)
    payload = parse_tool_json(await coding_tools._list_files("/dev/null"))
    assert payload == _sensitive_error("/dev/null")


async def test_read_file_relative_sensitive_escape_when_sandbox_off(coding_workspace, monkeypatch):
    use_coding_config(monkeypatch, sandbox=False)
    target = Path("/proc/cpuinfo").resolve()
    relative = os.path.relpath(target, coding_workspace.resolve())
    payload = parse_tool_json(await coding_tools._read_file(relative))
    assert payload == _sensitive_error("/proc/cpuinfo")


@pytest.mark.parametrize("tool", PATH_TOOLS)
async def test_tool_rejects_absolute_path_when_sandbox_on(coding_workspace, monkeypatch, tool):
    use_coding_config(monkeypatch, sandbox=True)
    outside = coding_workspace.parent / "outside.txt"
    outside.write_bytes(b"safe\n")
    payload = parse_tool_json(await _invoke(tool, str(outside)))
    assert payload == {"error": f"不允许使用绝对路径: {outside}"}
    assert outside.read_bytes() == b"safe\n"


async def test_read_file_rejects_absolute_path_inside_workspace_when_sandbox_on(
    coding_workspace, monkeypatch
):
    use_coding_config(monkeypatch, sandbox=True)
    target = coding_workspace / "inside.txt"
    target.write_bytes(b"inside\n")
    absolute = str(target.resolve())
    payload = parse_tool_json(await coding_tools._read_file(absolute))
    assert payload == {"error": f"不允许使用绝对路径: {absolute}"}
    assert target.read_bytes() == b"inside\n"


@pytest.mark.parametrize("tool", PATH_TOOLS)
async def test_tool_rejects_parent_segment_when_sandbox_on(coding_workspace, monkeypatch, tool):
    use_coding_config(monkeypatch, sandbox=True)
    outside = coding_workspace.parent / "escaped.txt"
    outside.write_bytes(b"safe\n")
    payload = parse_tool_json(await _invoke(tool, "../escaped.txt"))
    assert payload == {"error": "路径穿越检测失败: ../escaped.txt"}
    assert outside.read_bytes() == b"safe\n"


@pytest.mark.parametrize("tool", READ_LIST_WRITE)
async def test_read_write_list_reject_nested_parent_segment_when_sandbox_on(
    coding_workspace, monkeypatch, tool
):
    use_coding_config(monkeypatch, sandbox=True)
    outside = coding_workspace.parent / "nested-escaped.txt"
    outside.write_bytes(b"safe\n")
    relative = "sub/../../nested-escaped.txt"
    payload = parse_tool_json(await _invoke(tool, relative))
    assert payload == {"error": f"路径穿越检测失败: {relative}"}
    assert outside.read_bytes() == b"safe\n"


# Characterization: current behavior, possibly unintended
@pytest.mark.parametrize("tool", PATH_TOOLS)
async def test_symlink_to_outside_file_is_path_traversal(coding_workspace, monkeypatch, tool):
    use_coding_config(monkeypatch, sandbox=True)
    secret = coding_workspace.parent / "secret.txt"
    secret.write_bytes(b"safe\n")
    (coding_workspace / "escape").symlink_to(secret)
    payload = parse_tool_json(await _invoke(tool, "escape"))
    assert payload == {"error": "路径穿越检测失败: escape"}
    assert secret.read_bytes() == b"safe\n"


@pytest.mark.parametrize("tool", READ_LIST_WRITE)
async def test_symlink_directory_escape_is_path_traversal(coding_workspace, monkeypatch, tool):
    use_coding_config(monkeypatch, sandbox=True)
    outside = coding_workspace.parent / "outside-dir"
    outside.mkdir()
    secret = outside / "note.txt"
    secret.write_bytes(b"safe\n")
    (coding_workspace / "escape_dir").symlink_to(outside, target_is_directory=True)
    relative = "escape_dir" if tool == "list_files" else "escape_dir/note.txt"
    payload = parse_tool_json(await _invoke(tool, relative))
    assert payload == {"error": f"路径穿越检测失败: {relative}"}
    assert secret.read_bytes() == b"safe\n"


async def test_read_file_symlink_inside_workspace_when_sandbox_on(coding_workspace, monkeypatch):
    use_coding_config(monkeypatch, sandbox=True)
    target = coding_workspace / "inner.txt"
    target.write_bytes(b"inner\n")
    (coding_workspace / "inner_link").symlink_to(target)
    payload = parse_tool_json(await coding_tools._read_file("inner_link"))
    assert payload == {"content": "     1:inner", "total_lines": 1}


async def test_write_to_file_symlink_inside_workspace_when_sandbox_on(coding_workspace, monkeypatch):
    use_coding_config(monkeypatch, sandbox=True)
    target = coding_workspace / "inner.txt"
    target.write_bytes(b"old\n")
    (coding_workspace / "inner_link").symlink_to(target)
    payload = parse_tool_json(await coding_tools._write_to_file("inner_link", "new\n"))
    assert payload == {"message": "文件已写入: inner_link", "bytes_written": 4}
    assert target.read_bytes() == b"new\n"
    assert (coding_workspace / "inner_link").is_symlink()


# Characterization: current behavior, possibly unintended
async def test_list_files_symlink_inside_workspace_uses_resolved_directory(
    coding_workspace, monkeypatch
):
    use_coding_config(monkeypatch, sandbox=True)
    real = coding_workspace / "real"
    real.mkdir()
    (real / "a.txt").write_bytes(b"a\n")
    (coding_workspace / "linkdir").symlink_to(real, target_is_directory=True)
    payload = parse_tool_json(await coding_tools._list_files("linkdir"))
    assert payload == {"entries": ["real/a.txt"], "total": 1, "truncated": False}


async def test_read_file_dot_slash_when_sandbox_on(coding_workspace, monkeypatch):
    use_coding_config(monkeypatch, sandbox=True)
    (coding_workspace / "a.txt").write_bytes(b"hello\n")
    payload = parse_tool_json(await coding_tools._read_file("./a.txt"))
    assert payload == {"content": "     1:hello", "total_lines": 1}


async def test_read_file_parent_segment_stays_inside_when_sandbox_on(coding_workspace, monkeypatch):
    use_coding_config(monkeypatch, sandbox=True)
    (coding_workspace / "a.txt").write_bytes(b"hello\n")
    payload = parse_tool_json(await coding_tools._read_file("missing/../a.txt"))
    assert payload == {"content": "     1:hello", "total_lines": 1}


# Characterization: current behavior, possibly unintended
@pytest.mark.parametrize("tool", PATH_TOOLS)
async def test_symlink_loop_raises(coding_workspace, tool):
    first = coding_workspace / "loop1"
    second = coding_workspace / "loop2"
    first.symlink_to(second)
    second.symlink_to(first)
    with pytest.raises(RuntimeError) as caught:
        await _invoke(tool, "loop1")
    expected = f"Symlink loop from {str(coding_workspace.resolve() / 'loop1')!r}"
    assert str(caught.value) == expected
