"""Contract tests preventing src/tools/ from touching the host filesystem directly."""

from __future__ import annotations

from pathlib import Path

from tests.seam_scan import (
    TOOL_IMPORTS_SEAM_GUIDANCE,
    compare_allowlist,
    scan_source,
    scan_src_tree,
    select_tool_import_findings,
)
from tests.seam_tool_imports_allowlist import FROZEN, RECOGNIZED

ROOT = Path(__file__).resolve().parents[1]
_TOOL_SNIPPET = "src/tools/snippet.py"


def _counts(source: str, path: str = _TOOL_SNIPPET) -> dict[tuple[str, str], int]:
    return {
        (qualname, symbol): count
        for _path, qualname, symbol, count in select_tool_import_findings(scan_source(source, path))
    }


def test_tool_imports_sources_match_allowlist() -> None:
    assert not FROZEN, f"FROZEN must be empty: {sorted(FROZEN)}"
    actual = select_tool_import_findings(scan_src_tree(ROOT))
    errors = compare_allowlist(
        actual, FROZEN, RECOGNIZED, seam_guidance=TOOL_IMPORTS_SEAM_GUIDANCE,
    )
    assert not errors, "\n".join(errors)


def test_coding_tools_has_no_allowlist_entries() -> None:
    for table_name, table in (("FROZEN", FROZEN), ("RECOGNIZED", RECOGNIZED)):
        coding_entries = [key for key in table if key[0] == "src/tools/coding_tools.py"]
        assert not coding_entries, f"{table_name} must not list src/tools/coding_tools.py: {coding_entries}"


def test_import_os_and_os_path_are_reported() -> None:
    source = """
import os
import os.path
from os.path import join

def helper():
    import os as operating_system
    return join("a", "b"), operating_system
"""
    assert _counts(source) == {
        ("<module>", "import os"): 3,
        ("helper", "import os"): 1,
    }


def test_from_pathlib_import_path_and_aliased_imports_are_reported() -> None:
    source = """
from pathlib import Path
from pathlib import Path as FilePath
import shutil as sh
import glob as g
from tempfile import NamedTemporaryFile as TmpFile
import subprocess as sp
from fnmatch import fnmatch as match_name
"""
    assert _counts(source) == {
        ("<module>", "import pathlib"): 2,
        ("<module>", "import shutil"): 1,
        ("<module>", "import glob"): 1,
        ("<module>", "import tempfile"): 1,
        ("<module>", "import subprocess"): 1,
        ("<module>", "import fnmatch"): 1,
    }


def test_builtin_open_call_is_reported() -> None:
    source = """
import builtins as b
from builtins import open as builtin_open

def read_data(p):
    with open(p, "r") as f:
        data = f.read()
    with b.open(p, "r") as f2:
        data += f2.read()
    with builtin_open(p, "r") as f3:
        data += f3.read()
    return data
"""
    assert _counts(source) == {
        ("read_data", "open"): 3,
    }


def test_local_open_function_and_method_do_not_false_positive() -> None:
    source = """
def helper(obj):
    def open(path):
        return path
    return open("local"), obj.open("method")


def with_param(open):
    return open("param")


class Resource:
    def open(self):
        return self
"""
    assert _counts(source) == {}


def test_module_level_local_open_definition_does_not_false_positive() -> None:
    source = """
def open(path):
    return path

def caller():
    return open("defined-in-module")
"""
    assert _counts(source) == {}


def test_non_tools_paths_are_outside_tool_imports_scope() -> None:
    source = """
import os
from pathlib import Path

def read_it(p):
    return open(p)
"""
    assert _counts(source, "src/core/execution/local.py") == {}


def test_allowlist_rejects_unexpected_tool_import() -> None:
    actual = [("src/tools/new_tool.py", "<module>", "import os", 1)]
    errors = compare_allowlist(actual, {}, {}, seam_guidance=TOOL_IMPORTS_SEAM_GUIDANCE)
    assert len(errors) == 1
    assert "src/tools/new_tool.py" in errors[0]
    assert "import os" in errors[0]
    assert "actual 1" in errors[0] and "allowed 0" in errors[0]
    assert "src/core/execution/" in errors[0]
