"""Characterization tests for replace_in_file and apply_diff."""
from __future__ import annotations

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

INVALID_DIFF = (
    "未找到有效的 SEARCH/REPLACE 块。"
    "请使用格式: <<<<<<< SEARCH\\n原始代码\\n=======\\n新代码\\n>>>>>>> REPLACE"
)


async def test_replace_in_file_unique_match(coding_workspace):
    target = coding_workspace / "rep.txt"
    target.write_bytes(b"alpha beta\n")
    payload = parse_tool_json(await coding_tools._replace_in_file("rep.txt", "beta", "gamma"))
    assert payload == {"message": "文件已更新: rep.txt", "replacements": 1}
    assert target.read_bytes() == b"alpha gamma\n"


async def test_replace_in_file_replaces_once_when_new_text_contains_old(coding_workspace):
    target = coding_workspace / "rep.txt"
    target.write_bytes(b"a\n")
    payload = parse_tool_json(await coding_tools._replace_in_file("rep.txt", "a", "aa"))
    assert payload == {"message": "文件已更新: rep.txt", "replacements": 1}
    assert target.read_bytes() == b"aa\n"


async def test_replace_in_file_zero_matches_leaves_bytes(coding_workspace):
    target = coding_workspace / "rep.txt"
    target.write_bytes(b"alpha\n")
    payload = parse_tool_json(await coding_tools._replace_in_file("rep.txt", "missing", "x"))
    assert payload == {"error": "未找到要替换的文本"}
    assert target.read_bytes() == b"alpha\n"


async def test_replace_in_file_rejects_multiple_matches(coding_workspace):
    target = coding_workspace / "rep.txt"
    target.write_bytes(b"foo bar foo\n")
    payload = parse_tool_json(await coding_tools._replace_in_file("rep.txt", "foo", "baz"))
    assert payload == {"error": "找到 2 处匹配，old_str 不唯一，请提供更多上下文使其唯一"}
    assert target.read_bytes() == b"foo bar foo\n"


async def test_replace_in_file_crlf_with_lf_needle_rewrites_lf(coding_workspace):
    target = coding_workspace / "crlf.txt"
    target.write_bytes(b"foo\r\nbar\r\n")
    payload = parse_tool_json(await coding_tools._replace_in_file("crlf.txt", "foo\nbar", "zzz"))
    assert payload == {"message": "文件已更新: crlf.txt", "replacements": 1}
    assert target.read_bytes() == b"zzz\n"


async def test_replace_in_file_crlf_needle_uses_normalized_match(coding_workspace):
    target = coding_workspace / "crlf.txt"
    target.write_bytes(b"foo\r\nbar\r\n")
    payload = parse_tool_json(await coding_tools._replace_in_file("crlf.txt", "foo\r\nbar", "zzz"))
    assert payload == {"message": "文件已更新: crlf.txt", "replacements": 1}
    assert target.read_bytes() == b"zzz\n"


async def test_replace_in_file_direct_replacement_keeps_crlf_in_new_text(coding_workspace):
    target = coding_workspace / "rep.txt"
    target.write_bytes(b"foo\nEND\n")
    payload = parse_tool_json(await coding_tools._replace_in_file("rep.txt", "foo\n", "bar\r\n"))
    assert payload == {"message": "文件已更新: rep.txt", "replacements": 1}
    assert target.read_bytes() == b"bar\r\nEND\n"


# Characterization: current behavior, possibly unintended
async def test_replace_in_file_normalized_replacement_drops_crlf(coding_workspace):
    target = coding_workspace / "crlf.txt"
    target.write_bytes(b"foo\r\nEND\r\n")
    payload = parse_tool_json(
        await coding_tools._replace_in_file("crlf.txt", "foo\r\n", "bar\r\n")
    )
    assert payload == {"message": "文件已更新: crlf.txt", "replacements": 1}
    assert target.read_bytes() == b"bar\nEND\n"


async def test_replace_in_file_normalized_duplicate_is_rejected(coding_workspace):
    target = coding_workspace / "crlf.txt"
    original = b"foo\r\nfoo\r\n"
    target.write_bytes(original)
    payload = parse_tool_json(await coding_tools._replace_in_file("crlf.txt", "foo\r\n", "Z"))
    assert payload == {
        "error": "找到 2 处匹配（归一化后），old_str 不唯一，请提供更多上下文使其唯一"
    }
    assert target.read_bytes() == original


# Characterization: current behavior, possibly unintended
async def test_replace_in_file_empty_old_on_empty_file_inserts(coding_workspace):
    target = coding_workspace / "empty.txt"
    target.write_bytes(b"")
    payload = parse_tool_json(await coding_tools._replace_in_file("empty.txt", "", "X"))
    assert payload == {"message": "文件已更新: empty.txt", "replacements": 1}
    assert target.read_bytes() == b"X"


async def test_replace_in_file_empty_old_on_nonempty_file_is_not_unique(coding_workspace):
    target = coding_workspace / "ab.txt"
    target.write_bytes(b"ab")
    payload = parse_tool_json(await coding_tools._replace_in_file("ab.txt", "", "X"))
    assert payload == {"error": "找到 3 处匹配，old_str 不唯一，请提供更多上下文使其唯一"}
    assert target.read_bytes() == b"ab"


# Characterization: current behavior, possibly unintended
async def test_replace_in_file_allows_null_bytes(coding_workspace):
    target = coding_workspace / "nul.txt"
    target.write_bytes(b"keep\x00ME\n")
    payload = parse_tool_json(await coding_tools._replace_in_file("nul.txt", "ME", "YOU"))
    assert payload == {"message": "文件已更新: nul.txt", "replacements": 1}
    assert target.read_bytes() == b"keep\x00YOU\n"


# Characterization: current behavior, possibly unintended
async def test_replace_in_file_rewrites_invalid_utf8(coding_workspace):
    target = coding_workspace / "bad.txt"
    target.write_bytes(b"keep \xff END\n")
    payload = parse_tool_json(await coding_tools._replace_in_file("bad.txt", "END", "DONE"))
    assert payload == {"message": "文件已更新: bad.txt", "replacements": 1}
    assert target.read_bytes() == b"keep \xef\xbf\xbd DONE\n"


async def test_replace_in_file_missing(coding_workspace):
    payload = parse_tool_json(await coding_tools._replace_in_file("missing.txt", "a", "b"))
    assert payload == {"error": "文件不存在: missing.txt"}


async def test_replace_in_file_directory(coding_workspace):
    target = coding_workspace / "adir"
    target.mkdir()
    payload = parse_tool_json(await coding_tools._replace_in_file("adir", "a", "b"))
    resolved = str(target.resolve())
    assert payload == {"error": f"替换失败: [Errno 21] Is a directory: '{resolved}'"}


async def test_replace_in_file_over_size_limit_leaves_bytes(coding_workspace, monkeypatch):
    blob = b"abcd"
    use_coding_config(monkeypatch, max_file_size=3)
    target = coding_workspace / "sized.txt"
    target.write_bytes(blob)
    payload = parse_tool_json(await coding_tools._replace_in_file("sized.txt", "a", "b"))
    assert payload == {"error": "文件大小 4 bytes 超过限制 3 bytes"}
    assert target.read_bytes() == blob


async def test_apply_diff_exact_one_block(coding_workspace):
    target = coding_workspace / "a.py"
    target.write_bytes(b"alpha = 1\nbeta = 2\n")
    diff = search_replace_block("alpha = 1", "alpha = 3")
    payload = parse_tool_json(await coding_tools._apply_diff("a.py", diff))
    assert payload == {
        "file": "a.py",
        "blocks": [{"index": 0, "success": True, "message": "第 1 块：已应用"}],
        "total": 1,
        "succeeded": 1,
        "failed": 0,
    }
    assert target.read_bytes() == b"alpha = 3\nbeta = 2\n"


async def test_apply_diff_two_blocks(coding_workspace):
    target = coding_workspace / "a.py"
    target.write_bytes(b"alpha = 1\nbeta = 2\n")
    diff = (
        search_replace_block("alpha = 1", "alpha = 9")
        + "\n"
        + search_replace_block("beta = 2", "beta = 8")
    )
    payload = parse_tool_json(await coding_tools._apply_diff("a.py", diff))
    assert payload == {
        "file": "a.py",
        "blocks": [
            {"index": 0, "success": True, "message": "第 1 块：已应用"},
            {"index": 1, "success": True, "message": "第 2 块：已应用"},
        ],
        "total": 2,
        "succeeded": 2,
        "failed": 0,
    }
    assert target.read_bytes() == b"alpha = 9\nbeta = 8\n"


async def test_apply_diff_later_block_sees_earlier_replacement(coding_workspace):
    target = coding_workspace / "n.txt"
    target.write_bytes(b"foo\n")
    diff = search_replace_block("foo", "bar") + "\n" + search_replace_block("bar", "baz")
    payload = parse_tool_json(await coding_tools._apply_diff("n.txt", diff))
    assert payload["succeeded"] == 2
    assert payload["failed"] == 0
    assert target.read_bytes() == b"baz\n"


async def test_apply_diff_text_around_block_is_ignored(coding_workspace):
    target = coding_workspace / "a.txt"
    target.write_bytes(b"alpha\n")
    diff = "note\n" + search_replace_block("alpha", "beta") + "\nthanks\n"
    payload = parse_tool_json(await coding_tools._apply_diff("a.txt", diff))
    assert payload["succeeded"] == 1
    assert target.read_bytes() == b"beta\n"


# Characterization: current behavior, possibly unintended
async def test_apply_diff_partial_success_writes_completed_blocks(coding_workspace):
    target = coding_workspace / "a.py"
    target.write_bytes(b"alpha = 1\nbeta = 2\n")
    diff = search_replace_block("alpha = 1", "alpha = 7") + "\n" + search_replace_block("missing", "nope")
    payload = parse_tool_json(await coding_tools._apply_diff("a.py", diff))
    assert payload == {
        "file": "a.py",
        "blocks": [
            {"index": 0, "success": True, "message": "第 1 块：已应用"},
            {
                "index": 1,
                "success": False,
                "message": (
                    "第 2 块：未找到 SEARCH 文本。搜索起始内容: 'missing...'。"
                    "请使用 read_file 查看当前文件内容后重试。"
                ),
            },
        ],
        "total": 2,
        "succeeded": 1,
        "failed": 1,
    }
    assert target.read_bytes() == b"alpha = 7\nbeta = 2\n"


async def test_apply_diff_failed_block_still_allows_a_later_success(coding_workspace):
    target = coding_workspace / "j.txt"
    target.write_bytes(b"alpha\nbeta\n")
    diff = search_replace_block("missing", "x") + "\n" + search_replace_block("beta", "BETA")
    payload = parse_tool_json(await coding_tools._apply_diff("j.txt", diff))
    assert payload["blocks"][0]["success"] is False
    assert payload["blocks"][1] == {"index": 1, "success": True, "message": "第 2 块：已应用"}
    assert payload["succeeded"] == 1
    assert payload["failed"] == 1
    assert target.read_bytes() == b"alpha\nBETA\n"


async def test_apply_diff_all_blocks_missing_leaves_bytes(coding_workspace):
    target = coding_workspace / "a.py"
    original = b"alpha = 1\nbeta = 2\n"
    target.write_bytes(original)
    payload = parse_tool_json(await coding_tools._apply_diff("a.py", search_replace_block("nope", "x")))
    assert payload["succeeded"] == 0
    assert payload["failed"] == 1
    assert payload["blocks"][0]["message"] == (
        "第 1 块：未找到 SEARCH 文本。搜索起始内容: 'nope...'。"
        "请使用 read_file 查看当前文件内容后重试。"
    )
    assert target.read_bytes() == original


async def test_apply_diff_not_found_message_truncates_first_line(coding_workspace):
    target = coding_workspace / "a.txt"
    original = b"alpha\n"
    target.write_bytes(original)
    prefix = "z" * 100
    payload = parse_tool_json(
        await coding_tools._apply_diff("a.txt", search_replace_block(prefix, "x"))
    )
    assert payload["blocks"][0]["message"] == (
        "第 1 块：未找到 SEARCH 文本。"
        f"搜索起始内容: '{prefix[:80]}...'。"
        "请使用 read_file 查看当前文件内容后重试。"
    )
    assert target.read_bytes() == original


@pytest.mark.parametrize("diff", ["", "not a diff", "<<<<<<< SEARCH\nfoo\n>>>>>>> REPLACE"])
async def test_apply_diff_invalid_format(coding_workspace, diff):
    target = coding_workspace / "a.py"
    original = b"alpha\n"
    target.write_bytes(original)
    payload = parse_tool_json(await coding_tools._apply_diff("a.py", diff))
    assert payload == {"error": INVALID_DIFF}
    assert target.read_bytes() == original


@pytest.mark.parametrize("search", ["", "   "])
async def test_apply_diff_empty_search_is_skipped(coding_workspace, search):
    target = coding_workspace / "a.py"
    original = b"alpha = 1\n"
    target.write_bytes(original)
    diff = "<<<<<<< SEARCH\n" + search + "\n=======\nNEW\n>>>>>>> REPLACE"
    payload = parse_tool_json(await coding_tools._apply_diff("a.py", diff))
    assert payload == {
        "file": "a.py",
        "blocks": [{"index": 0, "success": False, "message": "第 1 块：SEARCH 部分为空，已跳过"}],
        "total": 1,
        "succeeded": 0,
        "failed": 1,
    }
    assert target.read_bytes() == original


async def test_apply_diff_exact_duplicate_is_rejected(coding_workspace):
    target = coding_workspace / "f.txt"
    original = b"foo\nfoo\n"
    target.write_bytes(original)
    payload = parse_tool_json(await coding_tools._apply_diff("f.txt", search_replace_block("foo", "bar")))
    assert payload["blocks"] == [{
        "index": 0,
        "success": False,
        "message": "第 1 块：SEARCH 文本匹配到 2 处，请提供更多上下文使其唯一",
    }]
    assert payload["succeeded"] == 0
    assert target.read_bytes() == original


async def test_apply_diff_stripped_match(coding_workspace):
    target = coding_workspace / "b.txt"
    target.write_bytes(b"hello foo\n")
    diff = "<<<<<<< SEARCH\n  foo  \n=======\n  bar  \n>>>>>>> REPLACE"
    payload = parse_tool_json(await coding_tools._apply_diff("b.txt", diff))
    assert payload["blocks"] == [{
        "index": 0,
        "success": True,
        "message": "第 1 块：已应用（宽松匹配）",
    }]
    assert target.read_bytes() == b"hello bar\n"


async def test_apply_diff_stripped_duplicate_is_rejected(coding_workspace):
    target = coding_workspace / "g.txt"
    original = b"foo\nfoo\n"
    target.write_bytes(original)
    diff = "<<<<<<< SEARCH\n  foo  \n=======\nbar\n>>>>>>> REPLACE"
    payload = parse_tool_json(await coding_tools._apply_diff("g.txt", diff))
    assert payload["blocks"][0]["message"] == (
        "第 1 块：经过宽松匹配后 SEARCH 文本仍匹配到 2 处，请提供更多上下文"
    )
    assert payload["succeeded"] == 0
    assert target.read_bytes() == original


async def test_apply_diff_whitespace_pattern_matches_different_indent(coding_workspace):
    target = coding_workspace / "c.py"
    target.write_bytes(b"def foo():\n    return 1\n")
    diff = search_replace_block("def foo():\n  return 1", "def foo():\n    return 2")
    payload = parse_tool_json(await coding_tools._apply_diff("c.py", diff))
    assert payload["blocks"][0]["message"] == "第 1 块：已应用（空白宽松匹配）"
    assert payload["succeeded"] == 1
    assert target.read_bytes() == b"def foo():\n    return 2\n"


async def test_apply_diff_whitespace_pattern_matches_tab(coding_workspace):
    target = coding_workspace / "d.txt"
    target.write_bytes(b"foo\tbar\n")
    payload = parse_tool_json(await coding_tools._apply_diff("d.txt", search_replace_block("foo bar", "foo-baz")))
    assert payload["blocks"][0]["message"] == "第 1 块：已应用（空白宽松匹配）"
    assert target.read_bytes() == b"foo-baz\n"


# Characterization: current behavior, possibly unintended
async def test_apply_diff_whitespace_pattern_does_not_check_uniqueness(coding_workspace):
    target = coding_workspace / "e.txt"
    target.write_bytes(b"foo  bar\nfoo\tbar\n")
    payload = parse_tool_json(await coding_tools._apply_diff("e.txt", search_replace_block("foo bar", "ZZ")))
    assert payload["blocks"] == [{
        "index": 0,
        "success": True,
        "message": "第 1 块：已应用（空白宽松匹配）",
    }]
    assert target.read_bytes() == b"ZZ\nfoo\tbar\n"


async def test_apply_diff_empty_replace_deletes_match(coding_workspace):
    target = coding_workspace / "h.txt"
    target.write_bytes(b"keep\nDROP\nkeep\n")
    payload = parse_tool_json(await coding_tools._apply_diff("h.txt", search_replace_block("DROP\n", "")))
    assert payload["succeeded"] == 1
    assert target.read_bytes() == b"keep\nkeep\n"


async def test_apply_diff_crlf_file_is_rewritten_with_lf(coding_workspace):
    target = coding_workspace / "i.txt"
    target.write_bytes(b"foo\r\nbar\r\n")
    payload = parse_tool_json(await coding_tools._apply_diff("i.txt", search_replace_block("foo\nbar", "zzz")))
    assert payload["blocks"][0]["message"] == "第 1 块：已应用"
    assert target.read_bytes() == b"zzz\n"


async def test_apply_diff_missing_file(coding_workspace):
    payload = parse_tool_json(
        await coding_tools._apply_diff("missing.txt", search_replace_block("a", "b"))
    )
    assert payload == {"error": "文件不存在: missing.txt"}


async def test_apply_diff_directory(coding_workspace):
    target = coding_workspace / "adir"
    target.mkdir()
    payload = parse_tool_json(await coding_tools._apply_diff("adir", search_replace_block("a", "b")))
    resolved = str(target.resolve())
    assert payload == {"error": f"读取文件失败: [Errno 21] Is a directory: '{resolved}'"}


async def test_apply_diff_over_size_limit_leaves_bytes(coding_workspace, monkeypatch):
    blob = b"abcd"
    use_coding_config(monkeypatch, max_file_size=3)
    target = coding_workspace / "k.txt"
    target.write_bytes(blob)
    payload = parse_tool_json(await coding_tools._apply_diff("k.txt", search_replace_block("a", "b")))
    assert payload == {"error": "文件大小 4 bytes 超过限制 3 bytes"}
    assert target.read_bytes() == blob
