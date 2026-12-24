"""Contract tests for the process-launch seam."""

from __future__ import annotations

from pathlib import Path

from tests.seam_process_spawn_allowlist import FROZEN, PLATFORM, RECOGNIZED
from tests.seam_scan import (
    PROCESS_SEAM_GUIDANCE,
    compare_allowlist,
    scan_source,
    scan_src_tree,
    select_process_findings,
)

ROOT = Path(__file__).resolve().parents[1]
_SNIPPET = "src/snippet.py"


def _counts(source: str, path: str = _SNIPPET) -> dict[tuple[str, str], int]:
    return {
        (qualname, symbol): count
        for _path, qualname, symbol, count in scan_source(source, path)
    }


def test_process_spawn_sources_match_allowlist() -> None:
    actual = select_process_findings(scan_src_tree(ROOT))
    errors = compare_allowlist(
        actual, FROZEN, RECOGNIZED, PLATFORM, seam_guidance=PROCESS_SEAM_GUIDANCE,
    )
    assert not errors, "\n".join(errors)


def test_assigned_asyncio_spawn_names_are_both_visible() -> None:
    source = """
import asyncio

async def launch(shell):
    create = asyncio.create_subprocess_shell if shell else asyncio.create_subprocess_exec
    await create("echo")
"""
    assert _counts(source) == {
        ("launch", "asyncio.create_subprocess_shell"): 1,
        ("launch", "asyncio.create_subprocess_exec"): 1,
    }


def test_from_import_and_module_alias_resolve_to_canonical_names() -> None:
    imported = """
from subprocess import run

def go():
    run(["true"])
"""
    aliased = """
import subprocess as sp

def go():
    sp.Popen(["true"])
"""
    assert _counts(imported) == {
        ("<module>", "import subprocess"): 1,
        ("go", "subprocess.run"): 1,
    }
    assert _counts(aliased) == {
        ("<module>", "import subprocess"): 1,
        ("go", "subprocess.Popen"): 1,
    }


def test_new_call_is_attributed_to_the_function_that_contains_it() -> None:
    source = """
import subprocess

def added():
    subprocess.run(["true"])
"""
    counts = _counts(source)
    assert counts[("<module>", "import subprocess")] == 1
    assert counts[("added", "subprocess.run")] == 1
    assert ("<module>", "subprocess.run") not in counts


def test_nested_function_qualname_includes_the_outer_function() -> None:
    source = """
import subprocess

def create_coding_tools_direct():
    async def _exec_cmd_wrapper():
        subprocess.run(["true"])
"""
    assert _counts(source)[("create_coding_tools_direct._exec_cmd_wrapper", "subprocess.run")] == 1


def test_pipe_and_process_types_are_not_launch_sites() -> None:
    source = """
import subprocess
import asyncio

def go():
    return subprocess.PIPE, asyncio.subprocess.PIPE
"""
    assert _counts(source) == {("<module>", "import subprocess"): 1}


def test_local_subprocess_module_is_not_the_stdlib() -> None:
    absolute = """
from src.workflow.nodes import subprocess

def go():
    subprocess.run(["true"])
    subprocess.Popen(["true"])
"""
    relative = """
from . import subprocess

def go():
    subprocess.run(["true"])
"""
    assert _counts(absolute) == {}
    assert _counts(relative, "src/workflow/nodes/__init__.py") == {}


def test_os_spawn_family_includes_aliases_and_skips_the_interpreter_path() -> None:
    source = """
import os
from os import system

def place():
    os.openpty()
    os.execve("/bin/sh", ["/bin/sh"], {})
    system("true")
    return os.executable
"""
    assert _counts(source) == {
        ("place", "os.openpty"): 1,
        ("place", "os.execve"): 1,
        ("place", "os.system"): 1,
    }


def test_owned_process_import_and_call_merge_but_the_def_does_not_count() -> None:
    imported = """
def go():
    from src.core.process_groups import spawn_owned_process
    spawn_owned_process("true", shell=True)
"""
    defined = """
async def spawn_owned_process():
    return None

def other():
    return spawn_owned_process()
"""
    assert _counts(imported) == {("go", "spawn_owned_process"): 2}
    assert _counts(defined, "src/core/process_groups.py") == {
        ("other", "spawn_owned_process"): 1,
    }


def test_allowlist_rejects_an_unexpected_reference() -> None:
    actual = [("src/a.py", "added", "subprocess.run", 1)]
    errors = compare_allowlist(actual, {}, {}, seam_guidance=PROCESS_SEAM_GUIDANCE)
    assert len(errors) == 1
    assert "src/a.py" in errors[0]
    assert "added" in errors[0]
    assert "subprocess.run" in errors[0]
    assert "actual 1" in errors[0] and "allowed 0" in errors[0]
    assert "core/process_groups" in errors[0]
    assert "execution-environment" in errors[0]


def test_allowlist_rejects_a_count_below_the_table() -> None:
    frozen = {("src/a.py", "go", "subprocess.run"): 2}
    actual = [("src/a.py", "go", "subprocess.run", 1)]
    errors = compare_allowlist(actual, frozen, {}, seam_guidance=PROCESS_SEAM_GUIDANCE)
    assert len(errors) == 1
    assert "actual 1" in errors[0] and "allowed 2" in errors[0]
    assert "Lower the allowlist count or delete this entry." in errors[0]


def test_allowlist_rejects_a_stale_key() -> None:
    frozen = {("src/a.py", "go", "os.execve"): 1}
    errors = compare_allowlist([], frozen, {}, seam_guidance=PROCESS_SEAM_GUIDANCE)
    assert len(errors) == 1
    assert "src/a.py" in errors[0]
    assert "go" in errors[0]
    assert "os.execve" in errors[0]
    assert "actual 0" in errors[0] and "allowed 1" in errors[0]
    assert "delete this entry" in errors[0]


def test_allowlist_rejects_a_key_in_both_tables() -> None:
    key = ("src/a.py", "go", "subprocess.run")
    errors = compare_allowlist(
        [(*key, 1)], {key: 1}, {key: 1}, seam_guidance=PROCESS_SEAM_GUIDANCE,
    )
    assert len(errors) == 1
    assert "both FROZEN and RECOGNIZED" in errors[0]


def test_frozen_allowlist_is_empty() -> None:
    assert FROZEN == {}
