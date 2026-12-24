"""Characterization tests for search_files, search_file, and list_files."""
from __future__ import annotations

import pytest

from src.tools import coding_tools
from tests.coding_file_tools_fixture import (  # noqa: F401
    RIPGREP_AVAILABLE,
    SEARCH_ENGINES,
    anyio_backend,
    assert_content_search,
    coding_workspace,
    execution_backend,
    force_search_engine,
    parse_tool_json,
    shutdown_execution_subprocess,
    use_coding_config,
)

pytestmark = pytest.mark.anyio
SKIP_DIR_NAMES = [
    ".git", "node_modules", "__pycache__", ".venv", "dist", "build", ".next", ".turbo", "target",
]


def _write(workspace, relative, text):
    path = workspace / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def _select(engine, monkeypatch, tmp_path):
    force_search_engine(engine, monkeypatch, tmp_path)


async def _search(path, regex, file_pattern=""):
    if file_pattern:
        return parse_tool_json(await coding_tools._search_files(path, regex, file_pattern))
    return parse_tool_json(await coding_tools._search_files(path, regex))


@pytest.mark.parametrize("engine", SEARCH_ENGINES)
async def test_search_files_regex_hit(coding_workspace, monkeypatch, tmp_path, engine):
    _select(engine, monkeypatch, tmp_path)
    _write(coding_workspace, "notes.txt", "alpha needle\nnope\nbeta needle\n")
    payload = await _search(".", "n..dle")
    assert_content_search(
        payload,
        engine=engine,
        total=2,
        ordered=True,
        matches=[
            {"file": "notes.txt", "line": 1, "content": "alpha needle"},
            {"file": "notes.txt", "line": 3, "content": "beta needle"},
        ],
    )


@pytest.mark.parametrize("engine", SEARCH_ENGINES)
async def test_search_files_no_match(coding_workspace, monkeypatch, tmp_path, engine):
    _select(engine, monkeypatch, tmp_path)
    _write(coding_workspace, "notes.txt", "alpha\n")
    payload = await _search(".", "not-present-zzz")
    assert payload == {"matches": [], "total": 0, "engine": engine}


@pytest.mark.parametrize("engine", SEARCH_ENGINES)
async def test_search_files_file_pattern(coding_workspace, monkeypatch, tmp_path, engine):
    _select(engine, monkeypatch, tmp_path)
    _write(coding_workspace, "keep.py", "needle\n")
    _write(coding_workspace, "skip.txt", "needle\n")
    payload = await _search(".", "needle", "*.py")
    assert_content_search(
        payload,
        engine=engine,
        total=1,
        matches=[{"file": "keep.py", "line": 1, "content": "needle"}],
    )


@pytest.mark.parametrize("engine", SEARCH_ENGINES)
async def test_search_files_empty_file_pattern_includes_every_text_file(
    coding_workspace, monkeypatch, tmp_path, engine
):
    _select(engine, monkeypatch, tmp_path)
    _write(coding_workspace, "keep.py", "needle\n")
    _write(coding_workspace, "skip.txt", "needle\n")
    payload = await _search(".", "needle", "")
    assert_content_search(
        payload,
        engine=engine,
        total=2,
        matches=[
            {"file": "keep.py", "line": 1, "content": "needle"},
            {"file": "skip.txt", "line": 1, "content": "needle"},
        ],
    )


@pytest.mark.parametrize("engine", SEARCH_ENGINES)
async def test_search_files_invalid_regex(coding_workspace, monkeypatch, tmp_path, engine):
    _select(engine, monkeypatch, tmp_path)
    _write(coding_workspace, "notes.txt", "alpha\n")
    payload = await _search(".", "[")
    assert payload == {"error": "搜索失败: unterminated character set at position 0"}


@pytest.mark.parametrize("engine", SEARCH_ENGINES)
async def test_search_files_truncates_lines_longer_than_500(
    coding_workspace, monkeypatch, tmp_path, engine
):
    _select(engine, monkeypatch, tmp_path)
    exact = "n" * 500
    over = "n" * 501
    _write(coding_workspace, "exact.txt", exact + "\n")
    _write(coding_workspace, "over.txt", over + "\n")
    payload = await _search(".", "n")
    assert_content_search(
        payload,
        engine=engine,
        total=2,
        matches=[
            {"file": "exact.txt", "line": 1, "content": exact},
            {"file": "over.txt", "line": 1, "content": over[:500] + "..."},
        ],
    )


@pytest.mark.parametrize("engine", SEARCH_ENGINES)
async def test_search_files_subdirectory_result_is_workspace_relative(
    coding_workspace, monkeypatch, tmp_path, engine
):
    _select(engine, monkeypatch, tmp_path)
    _write(coding_workspace, "nested/c.py", "value = 'needle'\n")
    payload = await _search("nested", "needle")
    assert_content_search(
        payload,
        engine=engine,
        total=1,
        ordered=True,
        matches=[{"file": "nested/c.py", "line": 1, "content": "value = 'needle'"}],
    )


@pytest.mark.parametrize("engine", SEARCH_ENGINES)
async def test_search_files_strips_trailing_whitespace(coding_workspace, monkeypatch, tmp_path, engine):
    _select(engine, monkeypatch, tmp_path)
    (coding_workspace / "pad.txt").write_bytes(b"needle  \n")
    payload = await _search(".", "needle")
    assert_content_search(
        payload,
        engine=engine,
        total=1,
        ordered=True,
        matches=[{"file": "pad.txt", "line": 1, "content": "needle"}],
    )


@pytest.mark.parametrize("engine", SEARCH_ENGINES)
@pytest.mark.parametrize(
    ("pattern", "expected_file"),
    [("*.py", "keep.py"), ("*.PY", "Foo.PY")],
)
async def test_search_files_file_pattern_is_case_sensitive(
    coding_workspace, monkeypatch, tmp_path, engine, pattern, expected_file
):
    _select(engine, monkeypatch, tmp_path)
    _write(coding_workspace, "keep.py", "needle case\n")
    _write(coding_workspace, "Foo.PY", "needle case\n")
    payload = await _search(".", "needle", pattern)
    assert_content_search(
        payload,
        engine=engine,
        total=1,
        matches=[{"file": expected_file, "line": 1, "content": "needle case"}],
    )


def _many_lines():
    return "".join(f"hit {index}\n" for index in range(101))


def _capped_matches():
    return [{"file": "many.txt", "line": index, "content": f"hit {index - 1}"} for index in range(1, 101)]


if RIPGREP_AVAILABLE:
    async def test_search_files_ripgrep_reports_total_above_returned_matches(
        coding_workspace, monkeypatch, tmp_path
    ):
        _select("ripgrep", monkeypatch, tmp_path)
        _write(coding_workspace, "many.txt", _many_lines())
        payload = await _search("many.txt", "hit")
        assert_content_search(payload, engine="ripgrep", total=101, ordered=True, matches=_capped_matches())


# Characterization: current behavior, possibly unintended
async def test_search_files_python_caps_total_at_returned_matches(
    coding_workspace, monkeypatch, tmp_path
):
    _select("python", monkeypatch, tmp_path)
    _write(coding_workspace, "many.txt", _many_lines())
    payload = await _search(".", "hit")
    assert_content_search(payload, engine="python", total=100, ordered=True, matches=_capped_matches())


def _skip_tree(workspace):
    for name in SKIP_DIR_NAMES:
        _write(workspace, f"{name}/skip.txt", f"NEEDLE {name}\n")
    _write(workspace, "kept.txt", "NEEDLE kept\n")
    _write(workspace, ".hidden/h.txt", "NEEDLE hidden\n")
    _write(workspace, ".secret.txt", "NEEDLE secret\n")


def _needle(path):
    if path == "kept.txt":
        return "NEEDLE kept"
    if path == ".secret.txt":
        return "NEEDLE secret"
    if path == ".hidden/h.txt":
        return "NEEDLE hidden"
    return f"NEEDLE {path.split('/')[0]}"


def _match_rows(paths):
    return [{"file": path, "line": 1, "content": _needle(path)} for path in paths]


# Characterization: current behavior, possibly unintended
if RIPGREP_AVAILABLE:
    async def test_search_files_ripgrep_does_not_apply_skip_dirs(coding_workspace, monkeypatch, tmp_path):
        _select("ripgrep", monkeypatch, tmp_path)
        _skip_tree(coding_workspace)
        payload = await _search(".", "NEEDLE")
        visible = [
            "__pycache__/skip.txt",
            "build/skip.txt",
            "dist/skip.txt",
            "kept.txt",
            "node_modules/skip.txt",
            "target/skip.txt",
        ]
        assert_content_search(payload, engine="ripgrep", total=len(visible), matches=_match_rows(visible))


async def test_search_files_python_skips_skip_dirs_and_reads_hidden(
    coding_workspace, monkeypatch, tmp_path
):
    _select("python", monkeypatch, tmp_path)
    _skip_tree(coding_workspace)
    payload = await _search(".", "NEEDLE")
    visible = [".hidden/h.txt", ".secret.txt", "kept.txt"]
    assert_content_search(payload, engine="python", total=len(visible), matches=_match_rows(visible))


# Characterization: current behavior, possibly unintended
if RIPGREP_AVAILABLE:
    async def test_search_files_ripgrep_glob_includes_hidden_file_not_hidden_directory(
        coding_workspace, monkeypatch, tmp_path
    ):
        _select("ripgrep", monkeypatch, tmp_path)
        _skip_tree(coding_workspace)
        payload = await _search(".", "NEEDLE", "*.txt")
        visible = [
            ".secret.txt",
            "__pycache__/skip.txt",
            "build/skip.txt",
            "dist/skip.txt",
            "kept.txt",
            "node_modules/skip.txt",
            "target/skip.txt",
        ]
        assert_content_search(payload, engine="ripgrep", total=len(visible), matches=_match_rows(visible))


# Characterization: current behavior, possibly unintended
async def test_search_files_python_reads_null_byte_line(coding_workspace, monkeypatch, tmp_path):
    _select("python", monkeypatch, tmp_path)
    (coding_workspace / "bin.dat").write_bytes(b"needle\x00bin\n")
    payload = await _search(".", "needle")
    assert_content_search(
        payload,
        engine="python",
        total=1,
        ordered=True,
        matches=[{"file": "bin.dat", "line": 1, "content": "needle\x00bin"}],
    )


# Characterization: current behavior, possibly unintended
if RIPGREP_AVAILABLE:
    async def test_search_files_ripgrep_stops_null_byte_line(coding_workspace, monkeypatch, tmp_path):
        _select("ripgrep", monkeypatch, tmp_path)
        (coding_workspace / "bin.dat").write_bytes(b"needle\x00bin\n")
        payload = await _search("bin.dat", "needle")
        assert_content_search(
            payload,
            engine="ripgrep",
            total=1,
            ordered=True,
            matches=[{"file": "bin.dat", "line": 1, "content": "needle"}],
        )


# Characterization: current behavior, possibly unintended
async def test_search_files_python_on_a_file_returns_no_matches(
    coding_workspace, monkeypatch, tmp_path
):
    _select("python", monkeypatch, tmp_path)
    _write(coding_workspace, "a.py", "def alpha():\n")
    payload = await _search("a.py", "alpha")
    assert payload == {"matches": [], "total": 0, "engine": "python"}


if RIPGREP_AVAILABLE:
    async def test_search_files_ripgrep_searches_a_file(coding_workspace, monkeypatch, tmp_path):
        _select("ripgrep", monkeypatch, tmp_path)
        _write(coding_workspace, "a.py", "def alpha():\n")
        payload = await _search("a.py", "alpha")
        assert_content_search(
            payload,
            engine="ripgrep",
            total=1,
            ordered=True,
            matches=[{"file": "a.py", "line": 1, "content": "def alpha():"}],
        )


@pytest.mark.parametrize("engine", SEARCH_ENGINES)
async def test_search_files_outside_directory_uses_absolute_paths(
    coding_workspace, monkeypatch, tmp_path, engine
):
    _select(engine, monkeypatch, tmp_path)
    use_coding_config(monkeypatch, sandbox=False)
    outside = coding_workspace.parent / "outside-search"
    _write(outside, "o.txt", "needle\n")
    payload = await _search(str(outside), "needle")
    assert_content_search(
        payload,
        engine=engine,
        total=1,
        ordered=True,
        matches=[{
            "file": str((outside / "o.txt").resolve()),
            "line": 1,
            "content": "needle",
        }],
    )


async def test_search_files_missing_directory(coding_workspace):
    payload = parse_tool_json(await coding_tools._search_files("missing-dir", "needle"))
    assert payload == {"error": "路径不存在: missing-dir"}


def _build_tree(workspace):
    _write(workspace, "b/c.txt", "c\n")
    _write(workspace, "a.txt", "a\n")
    _write(workspace, ".env", "e\n")
    _write(workspace, "d.txt", "d\n")
    _write(workspace, "node_modules/x.js", "x\n")
    _write(workspace, ".git/config", "g\n")
    _write(workspace, "pkg/Drawer.tsx", "z\n")
    _write(workspace, ".hidden/h.txt", "h\n")
    _write(workspace, "kept.js", "k\n")
    (workspace / "dir.txt").mkdir()


async def test_search_file_glob_lists_files_only(coding_workspace):
    _build_tree(coding_workspace)
    payload = parse_tool_json(await coding_tools._search_file(".", "*.txt"))
    assert payload == {
        "matches": ["a.txt", "d.txt", "b/c.txt"],
        "total": 3,
        "truncated": False,
        "pattern": "*.txt",
    }


async def test_search_file_defaults_match_explicit_arguments(coding_workspace):
    _build_tree(coding_workspace)
    default = await coding_tools._search_file(".", "*.txt")
    explicit = await coding_tools._search_file(".", "*.txt", recursive=True, caseSensitive=False)
    assert default == explicit


async def test_search_file_case_sensitive_glob(coding_workspace):
    _build_tree(coding_workspace)
    payload = parse_tool_json(await coding_tools._search_file(".", "*.TXT", caseSensitive=True))
    assert payload == {"matches": [], "total": 0, "truncated": False, "pattern": "*.TXT"}


async def test_search_file_case_insensitive_glob(coding_workspace):
    _build_tree(coding_workspace)
    payload = parse_tool_json(await coding_tools._search_file(".", "*.TXT", caseSensitive=False))
    assert payload == {
        "matches": ["a.txt", "d.txt", "b/c.txt"],
        "total": 3,
        "truncated": False,
        "pattern": "*.TXT",
    }


async def test_search_file_non_recursive(coding_workspace):
    _build_tree(coding_workspace)
    payload = parse_tool_json(await coding_tools._search_file(".", "*.txt", recursive=False))
    assert payload == {
        "matches": ["a.txt", "d.txt"],
        "total": 2,
        "truncated": False,
        "pattern": "*.txt",
    }


# Characterization: current behavior, possibly unintended
async def test_search_file_pattern_matches_basename_only(coding_workspace):
    _build_tree(coding_workspace)
    payload = parse_tool_json(await coding_tools._search_file(".", "b/*.txt"))
    assert payload == {"matches": [], "total": 0, "truncated": False, "pattern": "b/*.txt"}


async def test_search_file_skips_hidden_file(coding_workspace):
    _build_tree(coding_workspace)
    payload = parse_tool_json(await coding_tools._search_file(".", ".env"))
    assert payload == {"matches": [], "total": 0, "truncated": False, "pattern": ".env"}


async def test_search_file_skips_hidden_directory_and_skip_dirs(coding_workspace):
    _build_tree(coding_workspace)
    hidden = parse_tool_json(await coding_tools._search_file(".", "h.txt"))
    scripts = parse_tool_json(await coding_tools._search_file(".", "*.js"))
    assert hidden == {"matches": [], "total": 0, "truncated": False, "pattern": "h.txt"}
    assert scripts == {
        "matches": ["kept.js"],
        "total": 1,
        "truncated": False,
        "pattern": "*.js",
    }


async def test_search_file_drawer_glob(coding_workspace):
    _build_tree(coding_workspace)
    payload = parse_tool_json(await coding_tools._search_file(".", "*Drawer*.tsx"))
    assert payload == {
        "matches": ["pkg/Drawer.tsx"],
        "total": 1,
        "truncated": False,
        "pattern": "*Drawer*.tsx",
    }


async def test_search_file_no_results(coding_workspace):
    _build_tree(coding_workspace)
    payload = parse_tool_json(await coding_tools._search_file(".", "*.nope"))
    assert payload == {"matches": [], "total": 0, "truncated": False, "pattern": "*.nope"}


async def test_search_file_missing_directory(coding_workspace):
    payload = parse_tool_json(await coding_tools._search_file("missing", "*.txt"))
    assert payload == {"error": "路径不存在: missing"}


async def test_search_file_path_is_file(coding_workspace):
    _write(coding_workspace, "a.txt", "a\n")
    payload = parse_tool_json(await coding_tools._search_file("a.txt", "*.txt"))
    assert payload == {"error": "不是目录: a.txt"}


def _flat_files(workspace, count):
    for index in range(count):
        (workspace / f"f{index:04d}.txt").write_bytes(b"x\n")


def _flat_names(count):
    shown = min(count, 500)
    return [f"f{index:04d}.txt" for index in range(shown)]


@pytest.mark.parametrize(("count", "recursive"), [(499, True), (499, False), (501, True), (501, False)])
async def test_list_files_directory_cap(coding_workspace, count, recursive):
    _flat_files(coding_workspace, count)
    payload = parse_tool_json(await coding_tools._list_files(".", recursive=recursive))
    shown = _flat_names(count)
    assert payload == {"entries": shown, "total": len(shown), "truncated": len(shown) >= 500}


# Characterization: current behavior, possibly unintended
@pytest.mark.parametrize("recursive", [True, False])
async def test_list_files_truncated_when_entry_count_equals_cap(coding_workspace, recursive):
    _flat_files(coding_workspace, 500)
    payload = parse_tool_json(await coding_tools._list_files(".", recursive=recursive))
    assert payload == {"entries": _flat_names(500), "total": 500, "truncated": True}


@pytest.mark.parametrize(("count", "recursive"), [(499, True), (501, True), (501, False)])
async def test_search_file_directory_cap(coding_workspace, count, recursive):
    _flat_files(coding_workspace, count)
    payload = parse_tool_json(await coding_tools._search_file(".", "*.txt", recursive=recursive))
    shown = _flat_names(count)
    assert payload == {
        "matches": shown,
        "total": len(shown),
        "truncated": len(shown) >= 500,
        "pattern": "*.txt",
    }


# Characterization: current behavior, possibly unintended
async def test_search_file_truncated_when_match_count_equals_cap(coding_workspace):
    _flat_files(coding_workspace, 500)
    payload = parse_tool_json(await coding_tools._search_file(".", "*.txt"))
    assert payload == {
        "matches": _flat_names(500),
        "total": 500,
        "truncated": True,
        "pattern": "*.txt",
    }


async def test_list_files_recursive_entries(coding_workspace):
    _build_tree(coding_workspace)
    payload = parse_tool_json(await coding_tools._list_files("."))
    assert payload == {
        "entries": [
            ".hidden/",
            "b/",
            "dir.txt/",
            "pkg/",
            ".env",
            "a.txt",
            "d.txt",
            "kept.js",
            ".hidden/h.txt",
            "b/c.txt",
            "pkg/Drawer.tsx",
        ],
        "total": 11,
        "truncated": False,
    }


async def test_list_files_non_recursive_entries(coding_workspace):
    _build_tree(coding_workspace)
    payload = parse_tool_json(await coding_tools._list_files(".", recursive=False))
    assert payload == {
        "entries": [
            ".env",
            ".hidden/",
            "a.txt",
            "b/",
            "d.txt",
            "dir.txt/",
            "kept.js",
            "pkg/",
        ],
        "total": 8,
        "truncated": False,
    }


async def test_list_files_defaults_to_recursive(coding_workspace):
    _build_tree(coding_workspace)
    assert await coding_tools._list_files(".") == await coding_tools._list_files(".", recursive=True)


async def test_list_files_subdirectory_paths_are_workspace_relative(coding_workspace):
    _build_tree(coding_workspace)
    payload = parse_tool_json(await coding_tools._list_files("b"))
    assert payload == {"entries": ["b/c.txt"], "total": 1, "truncated": False}


async def test_list_files_empty_directory(coding_workspace):
    (coding_workspace / "empty").mkdir()
    payload = parse_tool_json(await coding_tools._list_files("empty"))
    assert payload == {"entries": [], "total": 0, "truncated": False}


async def test_list_files_missing_directory(coding_workspace):
    payload = parse_tool_json(await coding_tools._list_files("missing"))
    assert payload == {"error": "路径不存在: missing"}


async def test_list_files_path_is_file(coding_workspace):
    _write(coding_workspace, "a.txt", "a\n")
    payload = parse_tool_json(await coding_tools._list_files("a.txt"))
    assert payload == {"error": "不是目录: a.txt"}
