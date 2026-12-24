"""社区版删掉的东西不回来：不导入被删的模块，不出现约定的标识符，启动时不加载。"""

from __future__ import annotations

import ast
from collections.abc import Collection, Mapping
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tests.community_guard_lists import (
    ENTRY_PATHS_BY_IDENTIFIER,
    IDENTIFIER_EXCEPTIONS,
    REMOVED_IDENTIFIERS,
    REMOVED_MODULES,
    REMOVED_PACKAGES,
)
from tests.community_guard_scan import ROOT, imported_modules, parse, python_sources, real_sources

REMOVED_IMPORTS = {**REMOVED_MODULES, **REMOVED_PACKAGES}
SURFACE_BY_IDENTIFIER = {name: surface for surface, names in REMOVED_IDENTIFIERS.items() for name in names}


def report(errors: list[str]) -> str:
    if not errors:
        return ""
    return "\n".join([
        "社区版删掉的东西又出现了，或例外清单对不上：",
        *(f"- {error}" for error in errors),
        "如果这来自上游合并：保持删除，把带回来的代码去掉。确实只是同名的无关代码，或者要改变删除的决定，先停下来请维护者确认。",
        "维护者确认之前，不要自己改 tests/community_guard_lists.py 来放行。",
    ])


def removed_module(name: str) -> str | None:
    """The removed module that ``name`` is, or is inside of."""
    parts = name.split(".")
    return next((prefix for size in range(len(parts), 0, -1)
                 if (prefix := ".".join(parts[:size])) in REMOVED_IMPORTS), None)


def removed_among(names: list[str]) -> list[str]:
    return sorted({name for name in map(removed_module, names) if name})


def import_errors(sources: Mapping[str, str]) -> list[str]:
    errors = []
    for path, source in sources.items():
        own = removed_module(path.removesuffix(".py").removesuffix("/__init__").replace("/", "."))
        if own:
            errors.append(f"{path}：被删的模块又有了文件：{own}（{REMOVED_IMPORTS[own]}）")
        for node in ast.walk(parse(source)):
            names = imported_modules(path, node)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("src."):
                names = [node.value.partition(":")[0]]
            elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
                if ast.unparse(node.func).rpartition(".")[2] in {"import_module", "__import__", "find_spec"}:
                    names = [str(node.args[0].value)]
            errors += [f"{path}:{node.lineno}：导入了被删的模块 {name}（{REMOVED_IMPORTS[name]}）"
                       for name in removed_among(names)]
    return sorted(set(errors))


def identifiers(tree: ast.AST) -> dict[str, int]:
    """Complete names in code, and string constants that are exactly a name, with their first line.

    Comments, docstrings and longer text never match.
    """
    found: dict[str, int] = {}
    for node in ast.walk(tree):
        names: list[str | None] = [
            getattr(node, field, None) for field in ("id", "attr", "name", "arg", "asname", "rest")
        ]
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            names += node.names
        elif isinstance(node, ast.Constant):
            names.append(node.value if isinstance(node.value, str) else None)
        elif isinstance(node, ast.MatchClass):
            names += node.kwd_attrs
        elif isinstance(node, ast.ImportFrom):
            names += (node.module or "").split(".")
        if isinstance(node, ast.alias):
            names += node.name.split(".")
        for name in names:
            if isinstance(name, str):
                line = getattr(node, "lineno", 0)
                found[name] = min(found.get(name, line), line)
    return found


def identifier_errors(
    sources: Mapping[str, str], exceptions: Collection[tuple[str, str]] = tuple(IDENTIFIER_EXCEPTIONS),
) -> list[str]:
    errors, used = [], set()
    for path, source in sources.items():
        for name, line in identifiers(parse(source)).items():
            surface = SURFACE_BY_IDENTIFIER.get(name)
            if surface is None and path.startswith(ENTRY_PATHS_BY_IDENTIFIER.get(name, ("\0",))):
                surface = "只从入口去掉"
            if surface is None:
                continue
            if (path, name) in exceptions:
                used.add((path, name))
            else:
                errors.append(f"{path}:{line}：出现了被删的标识符 {name}（{surface}）")
    stale = [f"{path}：例外清单里的 {name} 已经不在这个文件里" for path, name in sorted(set(exceptions) - used)]
    return [*sorted(errors), *stale]


def test_removed_modules_are_not_imported() -> None:
    message = report(import_errors(real_sources()))
    if message:
        pytest.fail(message, pytrace=False)


def test_removed_identifiers_do_not_return() -> None:
    message = report(identifier_errors(real_sources()))
    if message:
        pytest.fail(message, pytrace=False)


def test_identifiers_are_listed_once() -> None:
    names = [name for group in REMOVED_IDENTIFIERS.values() for name in group]
    assert len(names) == len(set(names))
    assert not set(names) & set(ENTRY_PATHS_BY_IDENTIFIER)


@pytest.mark.parametrize("path,source,expected", [
    ("src/agent/added.py", "import src.memory.store", "src.memory"),
    ("src/agent/added.py", "def late():\n    from src.workspace import host", "src.workspace"),
    ("src/agent/added.py", "from src.agent import extension_sessions", "src.agent.extension_sessions"),
    ("src/agent/added.py", "from .extension_sessions import build", "src.agent.extension_sessions"),
    ("src/agent/added.py", "from ..mcp import remote_tools as rt", "src.mcp.remote_tools"),
    ("src/agent/__init__.py", "from . import detached_model_selection", "src.agent.detached_model_selection"),
    ("src/agent/added.py", "import importlib\nimportlib.import_module('src.memory.host')", "src.memory"),
    ("run.py", "worker_class = 'src.web.worker:StandardAsyncioWorker'", "src.web.worker"),
    ("src/database/added.py", "from psycopg.rows import dict_row", "psycopg"),
    ("src/database/added.py", "from langgraph.checkpoint.postgres.aio import Saver", "langgraph.checkpoint.postgres"),
    ("src/database/added.py", "import importlib\nimportlib.import_module('asyncpg')", "asyncpg"),
])
def test_import_check_catches(tmp_path, path, source, expected) -> None:
    file = tmp_path / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(source, encoding="utf-8")

    message = report(import_errors(python_sources(tmp_path)))
    assert f"导入了被删的模块 {expected}（" in message
    assert "先停下来请维护者确认" in message


def test_import_check_catches_a_returned_file_that_nothing_imports() -> None:
    errors = import_errors({"src/memory/__init__.py": "", "src/web/worker.py": "", "src/memory_usage.py": ""})
    assert [error.partition("：")[0] for error in errors] == ["src/memory/__init__.py", "src/web/worker.py"]


def test_import_check_ignores_similar_names() -> None:
    source = "import psycopg_binary\nfrom src.workspace_files import x\nfrom src.web import workers\nname = 'psycopg'\n"
    assert import_errors({"src/agent/added.py": source}) == []


@pytest.mark.parametrize("source", [
    "invocation_context = None",
    "def turn(message, *, invocation_context=None):\n    pass",
    "turn(message, invocation_context=value)",
    "session.invocation_context",
    "def invocation_context():\n    pass",
    "class invocation_context:\n    pass",
    "from src.session.context import invocation_context",
    "from src.session.context import current as invocation_context",
    "getattr(session, 'invocation_context', None)",
    "body = {'invocation_context': {}}",
])
def test_identifier_check_catches_every_form(source) -> None:
    message = report(identifier_errors({"src/agent/added.py": source}, exceptions=()))
    assert "src/agent/added.py:1：出现了被删的标识符 invocation_context（调用上下文）" in message
    assert "先停下来请维护者确认" in message


@pytest.mark.parametrize("name", sorted({*SURFACE_BY_IDENTIFIER, *ENTRY_PATHS_BY_IDENTIFIER}))
def test_identifier_check_catches_every_listed_name(name) -> None:
    path = "src/extension_api/added.py"
    assert identifier_errors({path: f"value.{name}"}, exceptions=())[0].startswith(f"{path}:1：出现了被删的标识符 {name}（")


def test_identifier_check_ignores_longer_names_comments_and_text() -> None:
    source = (
        "'The invocation_context is gone.'\n"
        "# invocation_context\nmodel_context_window = 1\nMODEL = 'model_context_window'\n"
        "message = 'no invocation_context here'\n_model_params_override = 2\n"
    )
    assert identifier_errors({"src/agent/added.py": source}, exceptions=()) == []


def test_entry_only_names_stay_allowed_inside() -> None:
    source = "def create_task(execution_budget=None):\n    pass"
    assert identifier_errors({"src/workflow/manager_lifecycle.py": source}, exceptions=()) == []
    for path in ("src/web/workflow_request_models.py", "src/workflow/runtime.py"):
        assert identifier_errors({path: source}, exceptions=()) == [
            f"{path}:1：出现了被删的标识符 execution_budget（只从入口去掉）"]


def test_exception_covers_one_file_and_must_still_match() -> None:
    exceptions = {("src/a.py", "model_context")}
    source = "FIELDS = {'model_context'}"
    assert identifier_errors({"src/a.py": source}, exceptions) == []
    assert identifier_errors({"src/a.py": source, "src/b.py": source}, exceptions) == [
        "src/b.py:1：出现了被删的标识符 model_context（产品上下文）"]
    assert identifier_errors({"src/a.py": ""}, exceptions) == ["src/a.py：例外清单里的 model_context 已经不在这个文件里"]


# --- 启动导入 ---------------------------------------------------------------

LOADED_MODULES = "import json, sys\nimport src.web_server\nprint('\\nLOADED ' + json.dumps(sorted(sys.modules)))"


def startup_errors(root: Path, data_dir: Path) -> list[str]:
    """Import the web server in a child process and name the removed modules it loaded."""
    env = {key: value for key, value in os.environ.items()
           if key not in {"DETERMINFLOW_LOCAL_HOST_CHECK", "PYTHONPATH"}}
    env.update(DETERMINFLOW_DATA_DIR=str(data_dir), PYTHON_DOTENV_DISABLED="1", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, "-c", LOADED_MODULES], cwd=root, env=env,
                            capture_output=True, text=True, check=False)
    if result.returncode:
        return [f"导入 src.web_server 失败：{result.stderr.strip()[-2000:]}"]
    loaded = json.loads(result.stdout.rpartition("\nLOADED ")[2])
    assert "src.web_server" in loaded
    return [f"启动时加载了 {name}（{REMOVED_IMPORTS[name]}）"
            for name in removed_among(loaded)]


def test_web_server_starts_without_removed_modules(tmp_path) -> None:
    message = report(startup_errors(ROOT, tmp_path / "data"))
    if message:
        pytest.fail(message, pytrace=False)


@pytest.mark.parametrize("name", ["psycopg", "psycopg2", "gunicorn", "asyncpg", "hindsight_client", "src.memory"])
def test_startup_check_catches_a_loaded_module(tmp_path, name) -> None:
    module = tmp_path.joinpath(*name.split("."))
    module.mkdir(parents=True)
    (module / "__init__.py").touch()
    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / "src/web_server.py").write_text(f"try:\n    import {name}\nexcept ImportError:\n    pass\n")

    assert startup_errors(tmp_path, tmp_path / "data") == [f"启动时加载了 {name}（{REMOVED_IMPORTS[name]}）"]


def test_startup_check_reports_a_failed_import(tmp_path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src/web_server.py").write_text("import src.not_there\n")

    [error] = startup_errors(tmp_path, tmp_path / "data")
    assert "导入 src.web_server 失败" in error and "src.not_there" in error
