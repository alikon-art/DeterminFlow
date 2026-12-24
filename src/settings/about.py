"""设置里的关于信息：版本号和构建提交号。"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

_UNSET = object()
_cached_commit: str | None | object = _UNSET


def clear_about_commit_cache() -> None:
    """测试用来丢掉已缓存的 HEAD。正常进程只读一次。"""
    global _cached_commit
    _cached_commit = _UNSET


def about_version() -> str:
    """DETERMINFLOW_APP_VERSION 优先，否则用 pyproject.toml 的项目版本号，都没有时是 unknown。"""
    configured = os.getenv("DETERMINFLOW_APP_VERSION", "").strip()
    if configured:
        return configured
    return _project_version()


def _project_version() -> str:
    from src.config import BASE_DIR

    path = BASE_DIR / "pyproject.toml"
    try:
        with path.open("rb") as handle:
            version = str(tomllib.load(handle).get("project", {}).get("version") or "").strip()
    except (OSError, tomllib.TOMLDecodeError):
        return "unknown"
    return version or "unknown"


def about_commit() -> str | None:
    """环境变量优先。否则在代码目录是 Git 仓库时读一次 HEAD 并缓存。"""
    configured = os.getenv("DETERMINFLOW_BUILD_COMMIT", "").strip()
    if configured:
        return configured
    global _cached_commit
    if _cached_commit is not _UNSET:
        return _cached_commit  # type: ignore[return-value]
    from src.config import BASE_DIR

    commit = _read_head_commit(BASE_DIR)
    _cached_commit = commit
    return commit


def about_payload() -> dict[str, str | None]:
    return {"version": about_version(), "commit": about_commit()}


def _read_head_commit(root: Path) -> str | None:
    git_dir = _resolve_git_dir(root)
    if git_dir is None:
        return None
    head = _read_text(git_dir / "HEAD")
    if head is None:
        return None
    if head.startswith("ref:"):
        ref = head.split(":", 1)[1].strip()
        if not ref:
            return None
        resolved = _read_text(git_dir / ref) or _read_text(_common_dir(git_dir) / ref)
        if resolved is None:
            resolved = _packed_ref(git_dir, ref) or _packed_ref(_common_dir(git_dir), ref)
        head = resolved or ""
    return _short_commit(head)


def _resolve_git_dir(root: Path) -> Path | None:
    git_path = root / ".git"
    if git_path.is_dir():
        return git_path
    if not git_path.is_file():
        return None
    text = _read_text(git_path)
    if text is None or not text.startswith("gitdir:"):
        return None
    raw = Path(text.split(":", 1)[1].strip())
    if not raw.is_absolute():
        raw = (root / raw).resolve()
    return raw if raw.is_dir() else None


def _common_dir(git_dir: Path) -> Path:
    pointer = _read_text(git_dir / "commondir")
    if pointer is None:
        return git_dir
    raw = Path(pointer)
    if not raw.is_absolute():
        raw = (git_dir / raw).resolve()
    return raw


def _packed_ref(git_dir: Path, ref: str) -> str | None:
    text = _read_text(git_dir / "packed-refs")
    if text is None:
        return None
    for line in text.splitlines():
        if not line or line.startswith("#") or line.startswith("^"):
            continue
        sha, _, name = line.partition(" ")
        if name.strip() == ref:
            return sha.strip()
    return None


def _read_text(path: Path) -> str | None:
    try:
        if not path.is_file():
            return None
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None


def _short_commit(value: str) -> str | None:
    candidate = value.strip()
    if len(candidate) < 7 or any(char not in "0123456789abcdefABCDEF" for char in candidate):
        return None
    return candidate[:12]
