"""Per-session Git worktrees.

The caller owns the session lifecycle. This module creates one linked worktree under a
caller-supplied root, records where it came from, and removes it again. Git is invoked
with an argument list, a timeout, and no network operation of our own.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

GIT_TIMEOUT_SECONDS = 120
_HINT_MAX = 40
_SESSION_ID = re.compile(r"^[A-Za-z0-9_-]+$")
_SHA = re.compile(r"^[0-9a-f]{40}$|^[0-9a-f]{64}$")
_RECORD_FIELDS = ("path", "branch", "base_commit", "repo_path")

__all__ = [
    "WorktreeError",
    "WorktreeInfo",
    "create_worktree",
    "git_head_commit",
    "load_worktree_info",
    "main_repository",
    "remove_worktree",
]


@dataclass(frozen=True)
class WorktreeInfo:
    path: str
    branch: str
    base_commit: str
    repo_path: str


class WorktreeError(Exception):
    """消息是给用户看的简体中文原因。"""


def main_repository(path: str) -> str | None:
    """Absolute path of the main work tree, or None for a non-repo or a bare repo."""
    if not isinstance(path, str) or not path.strip() or shutil.which("git") is None:
        return None
    candidate = Path(path)
    try:
        if not candidate.exists():
            return None
    except OSError:
        return None
    bare = _run(str(candidate), "rev-parse", "--is-bare-repository")
    if bare.returncode != 0 or _stdout(bare) != "false":
        return None
    common = _run(str(candidate), "rev-parse", "--path-format=absolute", "--git-common-dir")
    if common.returncode != 0:
        return None
    text = _stdout(common)
    if not text:
        return None
    common_path = Path(text)
    if not common_path.is_absolute():
        common_path = (candidate / common_path).resolve()
    parent = common_path.parent
    if not parent.is_dir():
        return None
    return str(parent)


def git_head_commit(folder: str) -> str:
    """读取发起方工作目录当前的 HEAD 提交 SHA，确保链式 worktree 基于发起方当前提交。"""
    if shutil.which("git") is None:
        raise WorktreeError("未找到 git 命令")
    env = os.environ.copy()
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["LC_ALL"] = "C"
    try:
        completed = subprocess.run(
            ["git", "-C", folder, "-c", "core.quotepath=off", "rev-parse", "--verify", "--quiet", "HEAD^{commit}"],
            capture_output=True,
            timeout=GIT_TIMEOUT_SECONDS,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise WorktreeError("git 超时未返回") from error
    except OSError as error:
        raise WorktreeError("无法执行 git 命令") from error
    sha = completed.stdout.decode("utf-8", errors="replace").strip().lower()
    if completed.returncode != 0 or not sha:
        raise WorktreeError("这个仓库还没有提交，不能建立 worktree")
    return sha


def create_worktree(
    repo_path: str, root: Path, session_id: str, base_ref: str, branch_hint: str | None,
) -> WorktreeInfo:
    """Create ``root / session_id`` from ``base_ref`` and write ``root / {session_id}.json``."""
    record_path = _record_path(root, session_id)
    root = record_path.parent
    worktree_path = root / session_id
    if shutil.which("git") is None:
        raise WorktreeError("未找到 git 命令")
    main = main_repository(repo_path)
    if main is None:
        raise WorktreeError("这个路径不是可用的 Git 仓库")
    _require_commit(main)
    base = _resolve_commit(main, base_ref)
    branch = _branch_name(session_id, branch_hint)
    if _branch_exists(main, branch):
        raise WorktreeError(f"分支 {branch} 已经存在")
    if worktree_path.exists():
        raise WorktreeError("worktree 目录已经存在")
    if record_path.exists():
        raise WorktreeError("这个会话已经有 worktree 记录")
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise WorktreeError("无法创建 worktree 根目录") from error
    try:
        _git(main, "worktree", "add", "-b", branch, str(worktree_path), base, failure="建立 worktree 失败")
        info = WorktreeInfo(path=str(worktree_path), branch=branch, base_commit=base, repo_path=main)
        _write_record(record_path, info)
        return info
    except Exception as error:
        # ``worktree add -b`` can leave the new branch behind when checkout fails.
        # The branch was absent before this call, so it is safe to delete.
        _cleanup_created(main, worktree_path, branch, record_path)
        if isinstance(error, WorktreeError):
            raise
        raise WorktreeError("建立 worktree 失败") from error


def load_worktree_info(root: Path, session_id: str) -> WorktreeInfo | None:
    record = _record_path(root, session_id)
    if not record.is_file():
        return None
    return _parse_record(record)


def remove_worktree(root: Path, session_id: str) -> bool | None:
    """Remove the worktree. True keeps the branch, False deletes it, None means no record."""
    record = _record_path(root, session_id)
    if not record.is_file():
        return None
    info = _parse_record(record)
    repo = Path(info.repo_path)
    if not repo.exists():
        record.unlink()
        return True
    if not repo.is_dir():
        raise WorktreeError("worktree 记录里的仓库路径不可用")
    worktree = Path(info.path)
    if worktree.is_dir():
        _git(str(repo), "worktree", "remove", "--force", "--", str(worktree), failure="移除 worktree 失败")
    else:
        _git(str(repo), "worktree", "prune", failure="清理 worktree 登记失败")
    kept = _release_branch(str(repo), info)
    record.unlink()
    return kept


def _record_path(root: Path, session_id: str) -> Path:
    _validate_session_id(session_id)
    root_abs = Path(root).resolve()
    record = root_abs / f"{session_id}.json"
    if record.parent != root_abs:
        raise WorktreeError("会话编号只能包含字母、数字、连字符和下划线")
    return record


def _validate_session_id(session_id: str) -> None:
    if not isinstance(session_id, str) or _SESSION_ID.fullmatch(session_id) is None:
        raise WorktreeError("会话编号只能包含字母、数字、连字符和下划线")


def _clean_branch_hint(hint: str | None) -> str | None:
    if hint is None:
        return None
    kept = "".join(
        character for character in hint
        if character.isascii() and (character.isalnum() or character in "._-")
    )
    cleaned = kept.lstrip("-.").replace("..", "")[:_HINT_MAX]
    return cleaned or None


def _branch_name(session_id: str, hint: str | None) -> str:
    label = _clean_branch_hint(hint) or "session"
    return f"df/{label}-{session_id[:8]}"


def _require_commit(repo: str) -> None:
    completed = _run(repo, "rev-list", "--max-count=1", "--all")
    if completed.returncode != 0:
        detail = _stderr_line(completed)
        raise WorktreeError(f"无法读取仓库提交：{detail}" if detail else "无法读取仓库提交")
    if not _stdout(completed):
        raise WorktreeError("这个仓库还没有提交，不能建立 worktree")


def _resolve_commit(repo: str, base_ref: str) -> str:
    if not isinstance(base_ref, str) or not base_ref.strip() or any(char in base_ref for char in "\n\r\x00"):
        raise WorktreeError("无法解析基线提交")
    completed = _run(
        repo, "rev-parse", "--verify", "--quiet", "--end-of-options", f"{base_ref}^{{commit}}",
    )
    sha = _stdout(completed).lower()
    if completed.returncode != 0 or _SHA.fullmatch(sha) is None:
        raise WorktreeError("无法解析基线提交")
    return sha


def _safe_branch(branch: str) -> bool:
    if (
        not branch.isascii() or branch.startswith("-") or ".." in branch or "@{" in branch
        or branch.endswith("/") or branch.endswith(".lock") or "//" in branch
    ):
        return False
    return all(character.isalnum() or character in "._/-" for character in branch)


def _safe_absolute(value: str) -> bool:
    if not value or any(char in value for char in "\n\r\x00"):
        return False
    path = Path(value)
    return path.is_absolute() and ".." not in path.parts


def _parse_record(record: Path) -> WorktreeInfo:
    try:
        data = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise WorktreeError("worktree 记录文件已损坏") from error
    if not isinstance(data, dict):
        raise WorktreeError("worktree 记录文件已损坏")
    values: dict[str, str] = {}
    for key in _RECORD_FIELDS:
        value = data.get(key)
        if not isinstance(value, str) or not value:
            raise WorktreeError("worktree 记录文件已损坏")
        values[key] = value
    if _SHA.fullmatch(values["base_commit"].lower()) is None:
        raise WorktreeError("worktree 记录文件已损坏")
    if (
        not _safe_branch(values["branch"])
        or not _safe_absolute(values["path"])
        or not _safe_absolute(values["repo_path"])
    ):
        raise WorktreeError("worktree 记录文件已损坏")
    return WorktreeInfo(
        path=values["path"], branch=values["branch"], base_commit=values["base_commit"], repo_path=values["repo_path"],
    )


def _write_record(record_path: Path, info: WorktreeInfo) -> None:
    payload = json.dumps(
        {key: getattr(info, key) for key in _RECORD_FIELDS}, ensure_ascii=False,
    ).encode("utf-8") + b"\n"
    temporary: Path | None = None
    try:
        fd, temporary_name = tempfile.mkstemp(prefix=f".{record_path.stem}.", suffix=".tmp", dir=record_path.parent)
        temporary = Path(temporary_name)
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, record_path)
    except OSError as error:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise WorktreeError("无法写入 worktree 记录") from error


def _cleanup_created(repo: str, worktree_path: Path, branch: str, record_path: Path) -> None:
    try:
        _remove_record_files(record_path)
        _discard_worktree_path(repo, worktree_path)
        if _branch_exists(repo, branch):
            _git(repo, "branch", "-D", "--", branch, failure="删除分支失败")
    except Exception:
        return


def _remove_record_files(record_path: Path) -> None:
    if record_path.is_file():
        record_path.unlink()
    for temporary in record_path.parent.glob(f".{record_path.stem}.*tmp"):
        if temporary.is_file():
            temporary.unlink()


def _discard_worktree_path(repo: str, worktree_path: Path) -> None:
    try:
        if worktree_path.is_dir():
            try:
                _git(repo, "worktree", "remove", "--force", "--", str(worktree_path), failure="移除 worktree 失败")
            except WorktreeError:
                shutil.rmtree(worktree_path, ignore_errors=True)
                _git(repo, "worktree", "prune", failure="清理 worktree 登记失败")
        else:
            _git(repo, "worktree", "prune", failure="清理 worktree 登记失败")
    except WorktreeError:
        return


def _release_branch(repo: str, info: WorktreeInfo) -> bool:
    if not _branch_exists(repo, info.branch):
        return False
    if _commit_count(repo, info.base_commit, info.branch) > 0:
        return True
    _git(repo, "branch", "-D", "--", info.branch, failure="删除分支失败")
    return False


def _commit_count(repo: str, base: str, branch: str) -> int:
    text = _git(
        repo, "rev-list", "--count", "--end-of-options", f"{base}..{branch}",
        failure="无法判断分支是否有新提交",
    )
    try:
        return int(text)
    except ValueError as error:
        raise WorktreeError("无法判断分支是否有新提交") from error


def _branch_exists(repo: str, branch: str) -> bool:
    completed = _run(repo, "show-ref", "--verify", "--quiet", f"refs/heads/{branch}")
    return completed.returncode == 0


def _run(repo: str, *args: str) -> subprocess.CompletedProcess[bytes]:
    if shutil.which("git") is None:
        raise WorktreeError("未找到 git 命令")
    env = os.environ.copy()
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["LC_ALL"] = "C"
    try:
        return subprocess.run(
            ["git", "-C", repo, "-c", "core.quotepath=off", *args],
            capture_output=True,
            timeout=GIT_TIMEOUT_SECONDS,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise WorktreeError("git 超时未返回") from error
    except OSError as error:
        raise WorktreeError("无法执行 git 命令") from error


def _git(repo: str, *args: str, failure: str) -> str:
    completed = _run(repo, *args)
    if completed.returncode != 0:
        detail = _stderr_line(completed)
        raise WorktreeError(f"{failure}：{detail}" if detail else failure)
    return _stdout(completed)


def _stdout(completed: subprocess.CompletedProcess[bytes]) -> str:
    return completed.stdout.decode("utf-8", errors="replace").strip()


def _stderr_line(completed: subprocess.CompletedProcess[bytes]) -> str:
    lines = completed.stderr.decode("utf-8", errors="replace").strip().splitlines()
    return lines[-1][:300] if lines else ""
