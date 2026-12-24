"""Uncommitted Git changes of a session workspace, read for the chat workspace's 改动 tab.

Changes are the working tree against HEAD (or the empty tree before the first commit), including untracked files that
are not ignored. Paths are relative to the workspace, so a workspace inside a larger repository only sees its own
subtree. Git runs without optional locks so a refresh never contends with the user's own Git commands.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

GIT_TIMEOUT_SECONDS = 10
MAX_CHANGED_FILES = 500
MAX_DIFF_LINES = 2000
UNTRACKED_COUNT_LIMIT_BYTES = 1024 * 1024
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


class GitChangesError(RuntimeError):
    """Git could not be run or answered with an error the panel should show."""


def _git(workspace: str, *args: str, ok_codes: tuple[int, ...] = (0,)) -> bytes:
    if shutil.which("git") is None:
        raise GitChangesError("未找到 git 命令")
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"}
    try:
        completed = subprocess.run(
            ["git", "-C", workspace, "-c", "core.quotepath=off", *args],
            capture_output=True, timeout=GIT_TIMEOUT_SECONDS, env=env, check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise GitChangesError("git 超时未返回") from error
    if completed.returncode not in ok_codes:
        message = completed.stderr.decode("utf-8", errors="replace").strip().splitlines()
        raise GitChangesError(message[-1] if message else f"git 退出码 {completed.returncode}")
    return completed.stdout


def is_repository(workspace: str) -> bool:
    try:
        return _git(workspace, "rev-parse", "--is-inside-work-tree", ok_codes=(0, 128)).strip() == b"true"
    except GitChangesError:
        return False


def _base(workspace: str) -> str:
    head = _git(workspace, "rev-parse", "--verify", "--quiet", "HEAD", ok_codes=(0, 1)).strip()
    return "HEAD" if head else EMPTY_TREE


def _split_z(raw: bytes) -> list[str]:
    return [part.decode("utf-8", errors="replace") for part in raw.split(b"\0") if part]


def _looks_binary(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return b"\0" in handle.read(8192)
    except OSError:
        return False


def _untracked_entry(workspace: str, relative: str) -> dict:
    path = Path(workspace) / relative
    if _looks_binary(path):
        return {"path": relative, "status": "A", "additions": 0, "deletions": 0, "binary": True}
    additions = 0
    try:
        if path.stat().st_size <= UNTRACKED_COUNT_LIMIT_BYTES:
            with path.open("rb") as handle:
                data = handle.read()
            additions = data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)
    except OSError:
        pass
    return {"path": relative, "status": "A", "additions": additions, "deletions": 0, "binary": False}


def list_changes(workspace: str) -> dict:
    """The workspace's uncommitted changes, one entry per file, sorted by path."""
    if not is_repository(workspace):
        return {"repository": False, "files": [], "truncated": False}
    base = _base(workspace)
    statuses: dict[str, str] = {}
    parts = _split_z(_git(workspace, "diff", "--name-status", "--relative", "--no-renames", "-z", base))
    for status, path in zip(parts[0::2], parts[1::2]):
        statuses[path] = status[:1]
    counts: dict[str, tuple[int, int, bool]] = {}
    for line in _split_z(_git(workspace, "diff", "--numstat", "--relative", "--no-renames", "-z", base)):
        added, deleted, path = line.split("\t", 2)
        binary = added == "-"
        counts[path] = (0 if binary else int(added), 0 if binary else int(deleted), binary)
    files = []
    for path, status in statuses.items():
        added, deleted, binary = counts.get(path, (0, 0, False))
        files.append({"path": path, "status": status, "additions": added, "deletions": deleted, "binary": binary})
    for path in _split_z(_git(workspace, "ls-files", "--others", "--exclude-standard", "-z")):
        if path not in statuses:
            files.append(_untracked_entry(workspace, path))
    files.sort(key=lambda item: item["path"])
    return {"repository": True, "files": files[:MAX_CHANGED_FILES], "truncated": len(files) > MAX_CHANGED_FILES}


def _is_untracked(workspace: str, relative: str) -> bool:
    listed = _git(workspace, "ls-files", "--others", "--exclude-standard", "-z", "--", relative)
    return relative in _split_z(listed)


def file_diff(workspace: str, relative: str) -> dict:
    """Unified diff of one changed file; binary files carry no text and long diffs are cut at MAX_DIFF_LINES."""
    if not is_repository(workspace):
        raise GitChangesError("工作区不是 Git 仓库")
    flags = ("--no-color", "--no-ext-diff", "--no-renames")
    if _is_untracked(workspace, relative):
        raw = _git(workspace, "diff", *flags, "--no-index", "--", os.devnull, relative, ok_codes=(0, 1))
    else:
        raw = _git(workspace, "diff", *flags, "--relative", _base(workspace), "--", relative)
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    binary = any(line.startswith("Binary files ") and line.endswith(" differ") for line in lines[:8])
    if binary:
        return {"path": relative, "binary": True, "truncated": False, "total_lines": 0, "diff": ""}
    truncated = len(lines) > MAX_DIFF_LINES
    return {
        "path": relative,
        "binary": False,
        "truncated": truncated,
        "total_lines": len(lines),
        "diff": "\n".join(lines[:MAX_DIFF_LINES]) if truncated else text,
    }
