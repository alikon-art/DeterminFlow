"""Shared session, config, and search-engine helpers for coding file-tool tests.

Characterization tests import this module with a normal import so CI selection
can follow the static dependency. They call ``force_search_engine`` instead of
patching ``src.tools.coding_tools``.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

import src.config
import src.core.execution.resolver
from src.session.context import get_session_context, set_session_context
from tests.execution_subprocess_executor import shutdown_server, subprocess_environment_factory

SESSION_ID = "coding-file-tools"

# CI and product images do not install ripgrep. The CI runner treats any
# skipped test as a runner error, so cases that need ``rg`` are defined only
# when the executable is on PATH. That matches the conditional test definitions
# in tests/test_terminal_tools.py. SEARCH_ENGINES always includes "python",
# because an empty parametrize list is itself reported as skipped.
RIPGREP_AVAILABLE = shutil.which("rg") is not None
SEARCH_ENGINES = ["python", "ripgrep"] if RIPGREP_AVAILABLE else ["python"]


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def coding_workspace(tmp_path, request):
    """Install session context for one workspace and restore the previous dict.

    ``set_session_context`` replaces the whole context mapping. Indirect params:

    * ``{"workspace": False}`` sets ``session_id`` only.
    * ``{"missing": True}`` points ``workspace_path`` at a directory that is not created.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    spec = getattr(request, "param", None) or {}
    previous = dict(get_session_context())
    if spec.get("workspace") is False:
        set_session_context(session_id=SESSION_ID)
        yielded = workspace
    elif spec.get("missing"):
        yielded = tmp_path / "missing-workspace"
        set_session_context(workspace_path=str(yielded), session_id=SESSION_ID)
    else:
        set_session_context(workspace_path=str(workspace), session_id=SESSION_ID)
        yielded = workspace
    try:
        yield yielded
    finally:
        set_session_context(**previous)


@pytest.fixture(autouse=True, scope="function", params=["local", "subprocess"])
def execution_backend(request, monkeypatch):
    """Run this test on the in-process local backend or the subprocess backend."""
    if request.param == "subprocess":
        monkeypatch.setattr(
            src.core.execution.resolver,
            "local_environment_factory",
            subprocess_environment_factory,
        )
    return request.param


@pytest.fixture(autouse=True, scope="module")
def shutdown_execution_subprocess():
    """Stop the shared execution subprocess when the test module ends."""
    yield
    shutdown_server()


def use_coding_config(monkeypatch, *, sandbox=None, max_file_size=None):
    """Patch coding path limits on ``src.config`` for the current test."""
    if sandbox is not None:
        monkeypatch.setattr(src.config, "CODING_PATH_SANDBOX_ENABLED", sandbox)
    if max_file_size is not None:
        monkeypatch.setattr(src.config, "CODING_MAX_FILE_SIZE", max_file_size)


def force_search_engine(engine, monkeypatch, tmp_path: Path) -> None:
    """Select the content-search engine without patching tool internals.

    ``python`` puts an empty directory on ``PATH``. ``_search_with_ripgrep``
    runs ``rg`` with no shell, so a missing executable raises ``FileNotFoundError``
    and the tool falls back to the Python scanner.

    ``ripgrep`` keeps the process ``PATH``. If ``rg`` cannot be found, this
    raises ``AssertionError``: those cases are not collected, so reaching this
    branch means a test was defined by mistake.
    When ``rg`` is present, the child inherits an environment that cannot see
    the host's ripgrep config or global gitignore: ``HOME`` and
    ``XDG_CONFIG_HOME`` point at empty directories under ``tmp_path``,
    ``RIPGREP_CONFIG_PATH`` is removed, ``GIT_CONFIG_GLOBAL`` points at an
    empty file, and ``GIT_CONFIG_NOSYSTEM`` is ``1``.
    """
    if engine == "python":
        empty = tmp_path / "path-without-ripgrep"
        empty.mkdir(exist_ok=True)
        monkeypatch.setenv("PATH", str(empty))
        return
    if engine == "ripgrep":
        if shutil.which("rg") is None:
            raise AssertionError("ripgrep tests must not be collected when rg is absent")
        isolated_home = tmp_path / "ripgrep-home"
        isolated_xdg = tmp_path / "ripgrep-xdg"
        isolated_home.mkdir()
        isolated_xdg.mkdir()
        gitconfig = tmp_path / "ripgrep-gitconfig"
        gitconfig.write_text("")
        monkeypatch.setenv("HOME", str(isolated_home))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(isolated_xdg))
        monkeypatch.delenv("RIPGREP_CONFIG_PATH", raising=False)
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gitconfig))
        monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
        return
    raise AssertionError(f"unknown search engine: {engine}")


def parse_tool_json(raw: str) -> dict:
    if not isinstance(raw, str):
        raise AssertionError(f"tool result was {type(raw).__name__}, not str")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise AssertionError(f"tool JSON was not an object: {raw!r}")
    return parsed


def search_replace_block(search: str, replace: str) -> str:
    return f"<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE"


def assert_content_search(payload, *, engine, matches, total, ordered=False):
    assert set(payload) == {"matches", "total", "engine"}
    assert payload["engine"] == engine
    assert payload["total"] == total
    actual = payload["matches"]
    for item in actual:
        assert set(item) == {"file", "line", "content"}
    if ordered:
        assert actual == matches
        return

    def sort_key(item):
        return (item["file"], item["line"], item["content"])

    assert sorted(actual, key=sort_key) == sorted(matches, key=sort_key)
