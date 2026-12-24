"""Local git/worktree execution methods and the import gate around them."""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import pytest

from src.core.execution.contracts import LocalExecutionSettings
from src.core.execution.local import LocalExecutionEnvironment
from src.projects.git_changes import GitChangesError, file_diff, is_repository, list_changes
from src.projects.worktree import (
    WorktreeError,
    create_worktree,
    git_head_commit,
    main_repository,
    remove_worktree,
)

_OPERATION_MODULES = frozenset({"src.projects.git_changes", "src.projects.worktree"})
_ALLOWED_NAMES = frozenset({"GitChangesError", "WorktreeError", "WorktreeInfo"})
_EXECUTION_PREFIX = "src/core/execution/"
_COUNTEREXAMPLE = "\n".join([
    "from src.projects.git_changes import GitChangesError, list_changes",
    "from src.projects.worktree import WorktreeError, WorktreeInfo",
    "import src.projects.worktree as worktree",
    "",
    "def go(root):",
    "    raise GitChangesError('shown')",
    "    worktree.remove_worktree(root, 's1')",
    "    asyncio.to_thread(worktree.create_worktree, root)",
])


def _reject_run_io(*_args, **_kwargs):
    raise AssertionError("git methods must not use run_io")


def _environment(tmp_path: Path) -> LocalExecutionEnvironment:
    settings = LocalExecutionSettings(
        workspace_path=str(tmp_path),
        path_sandbox_enabled=True,
        max_file_size=1024,
    )
    return LocalExecutionEnvironment(settings, run_io=_reject_run_io)


def _run_git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo), "-c", "commit.gpgsign=false", *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return completed.stdout.strip()


def _init_repo(path: Path) -> str:
    path.mkdir()
    _run_git(path, "init", "-b", "main")
    (path / "README").write_text("hello\n", encoding="utf-8")
    _run_git(path, "add", "README")
    _run_git(path, "commit", "-m", "init")
    return _run_git(path, "rev-parse", "HEAD")


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        if parent is None:
            return None
        return f"{parent}.{node.attr}"
    return None


class _GitWorktreeVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self._aliases: dict[str, str] = {}
        self._stack: list[ast.AST] = []
        self.violations: list[tuple[int, str]] = []

    def visit(self, node: ast.AST):
        self._stack.append(node)
        try:
            super().visit(node)
        finally:
            self._stack.pop()

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name in _OPERATION_MODULES and alias.asname:
                self._aliases[alias.asname] = alias.name
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        if node.level == 0 and module in _OPERATION_MODULES:
            for alias in node.names:
                if alias.name == "*":
                    self.violations.append((node.lineno, f"star-imports {module}"))
                elif alias.name not in _ALLOWED_NAMES:
                    self.violations.append((node.lineno, f"imports {alias.name} from {module}"))
        elif node.level == 0 and module == "src.projects":
            for alias in node.names:
                if alias.name in {"git_changes", "worktree"}:
                    self._aliases[alias.asname or alias.name] = f"src.projects.{alias.name}"
        elif node.level == 0 and module == "src":
            for alias in node.names:
                if alias.name == "projects":
                    self._aliases[alias.asname or alias.name] = "src.projects"
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        module = self._module_of(node.value)
        if module is not None and node.attr not in _ALLOWED_NAMES:
            verb = "calls" if self._is_call(node) else "references"
            self.violations.append((node.lineno, f"{verb} {module}.{node.attr}"))
        self.generic_visit(node)

    def _is_call(self, node: ast.Attribute) -> bool:
        if len(self._stack) < 2:
            return False
        parent = self._stack[-2]
        return isinstance(parent, ast.Call) and parent.func is node

    def _module_of(self, node: ast.AST) -> str | None:
        dotted = _dotted_name(node)
        if dotted is None:
            return None
        if dotted in _OPERATION_MODULES:
            return dotted
        resolved = self._aliases.get(dotted)
        if resolved in _OPERATION_MODULES:
            return resolved
        head, dot, tail = dotted.partition(".")
        if not dot:
            return None
        head_module = self._aliases.get(head)
        if head_module is None:
            return None
        expanded = f"{head_module}.{tail}"
        if expanded in _OPERATION_MODULES:
            return expanded
        return None


def git_worktree_operation_violations(source: str, relative_path: str) -> list[str]:
    """Operation imports and module.function uses outside the execution package."""
    normalized = relative_path.replace("\\", "/")
    if normalized.startswith(_EXECUTION_PREFIX):
        return []
    visitor = _GitWorktreeVisitor()
    visitor.visit(ast.parse(source))
    return [f"{normalized}:{line}: {text}" for line, text in sorted(visitor.violations)]


def scan_src_git_worktree_operations(root: Path) -> list[str]:
    findings: list[str] = []
    for path in sorted((root / "src").rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        findings.extend(git_worktree_operation_violations(path.read_text(encoding="utf-8"), relative))
    return findings


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def git_identity(monkeypatch, tmp_path):
    config = tmp_path / "empty-gitconfig"
    config.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Git Seam Test")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "git-seam@example.com")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "Git Seam Test")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "git-seam@example.com")


@pytest.mark.anyio
async def test_git_is_repository_matches_direct_call(tmp_path, git_identity):
    repo = tmp_path / "repo"
    _init_repo(repo)
    plain = tmp_path / "plain"
    plain.mkdir()
    environment = _environment(tmp_path)
    assert await environment.git_is_repository(str(repo)) == is_repository(str(repo)) is True
    assert await environment.git_is_repository(str(plain)) == is_repository(str(plain)) is False


@pytest.mark.anyio
async def test_git_changes_matches_list_changes(tmp_path, git_identity):
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "README").write_text("hello\nchanged\n", encoding="utf-8")
    environment = _environment(tmp_path)
    assert await environment.git_changes(str(repo)) == list_changes(str(repo))


@pytest.mark.anyio
async def test_git_file_diff_matches_direct_call(tmp_path, git_identity):
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "README").write_text("hello\nchanged\n", encoding="utf-8")
    environment = _environment(tmp_path)
    assert await environment.git_file_diff(str(repo), "README") == file_diff(str(repo), "README")


@pytest.mark.anyio
async def test_git_main_repository_matches_direct_call(tmp_path, git_identity):
    repo = tmp_path / "repo"
    _init_repo(repo)
    plain = tmp_path / "plain"
    plain.mkdir()
    environment = _environment(tmp_path)
    assert await environment.git_main_repository(str(repo)) == main_repository(str(repo))
    assert await environment.git_main_repository(str(plain)) == main_repository(str(plain)) is None


@pytest.mark.anyio
async def test_git_head_commit_matches_direct_call(tmp_path, git_identity):
    repo = tmp_path / "repo"
    head = _init_repo(repo)
    environment = _environment(tmp_path)
    assert await environment.git_head_commit(str(repo)) == git_head_commit(str(repo)) == head


@pytest.mark.anyio
async def test_create_worktree_matches_direct_call(tmp_path, git_identity):
    repo = tmp_path / "repo"
    _init_repo(repo)
    root = tmp_path / "sessions"
    direct = create_worktree(str(repo), root, "sess-001", "HEAD", "Feature")
    assert remove_worktree(root, "sess-001") is False
    via_env = await _environment(tmp_path).create_worktree(
        str(repo), root, "sess-001", "HEAD", "Feature",
    )
    assert via_env == direct


@pytest.mark.anyio
async def test_remove_worktree_matches_direct_call(tmp_path, git_identity):
    repo = tmp_path / "repo"
    _init_repo(repo)
    root = tmp_path / "sessions"
    environment = _environment(tmp_path)
    assert await environment.remove_worktree(root, "missing1") == remove_worktree(root, "missing1") is None
    create_worktree(str(repo), root, "plainrem", "HEAD", None)
    direct = remove_worktree(root, "plainrem")
    create_worktree(str(repo), root, "plainrem", "HEAD", None)
    via_env = await environment.remove_worktree(root, "plainrem")
    assert direct is False
    assert via_env is False


@pytest.mark.anyio
async def test_git_file_diff_passes_git_changes_error_through(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    environment = _environment(tmp_path)
    with pytest.raises(GitChangesError) as via_env:
        await environment.git_file_diff(str(plain), "a.txt")
    with pytest.raises(GitChangesError) as direct:
        file_diff(str(plain), "a.txt")
    assert type(via_env.value) is GitChangesError
    assert str(via_env.value) == str(direct.value)


@pytest.mark.anyio
async def test_git_head_commit_passes_worktree_error_through(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    environment = _environment(tmp_path)
    with pytest.raises(WorktreeError) as via_env:
        await environment.git_head_commit(str(plain))
    with pytest.raises(WorktreeError) as direct:
        git_head_commit(str(plain))
    assert type(via_env.value) is WorktreeError
    assert str(via_env.value) == str(direct.value)


@pytest.mark.anyio
async def test_timeout_expired_passes_through(tmp_path, monkeypatch):
    def explode(_workspace: str) -> dict:
        raise subprocess.TimeoutExpired(["git"], 10)

    monkeypatch.setattr("src.projects.git_changes.list_changes", explode)
    environment = _environment(tmp_path)
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        await environment.git_changes(str(tmp_path))
    assert caught.value.timeout == 10
    assert caught.value.__cause__ is None


def test_src_outside_execution_does_not_use_git_or_worktree_operations():
    root = Path(__file__).resolve().parents[1]
    assert scan_src_git_worktree_operations(root) == []


def test_constructed_operation_import_and_call_are_reported():
    findings = git_worktree_operation_violations(_COUNTEREXAMPLE, "src/rogue.py")
    assert findings == [
        "src/rogue.py:1: imports list_changes from src.projects.git_changes",
        "src/rogue.py:7: calls src.projects.worktree.remove_worktree",
        "src/rogue.py:8: references src.projects.worktree.create_worktree",
    ]
    assert git_worktree_operation_violations(_COUNTEREXAMPLE, "src/core/execution/local_git.py") == []
