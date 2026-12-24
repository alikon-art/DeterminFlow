"""Local file discovery for the composer (single-machine use).

The composer references files by their real path instead of uploading them, so the browser
asks the backend, which runs on the same computer, to list folders and find files.
"""
from __future__ import annotations

import os
from pathlib import Path

_SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".next", ".nuxt", ".turbo", ".cache", "dist", "build", "target",
})
_LIST_LIMIT = 2000
_SCAN_LIMIT = 20000


class LocalFileError(ValueError):
    """A path that cannot be listed, with a message for the user."""


def list_local_dir(raw_path: str | None, *, show_hidden: bool = False) -> dict:
    """One folder's entries, folders first; the home folder when no path is given."""
    text = (raw_path or "").strip()
    folder = Path(text).expanduser() if text else Path.home()
    if not folder.is_absolute():
        raise LocalFileError("请填写完整路径")
    try:
        folder = folder.resolve(strict=True)
    except (FileNotFoundError, OSError) as error:
        raise LocalFileError(f"找不到文件夹：{text}") from error
    if not folder.is_dir():
        raise LocalFileError(f"不是文件夹：{text}")
    entries: list[dict] = []
    try:
        with os.scandir(folder) as iterator:
            for entry in iterator:
                if not show_hidden and entry.name.startswith("."):
                    continue
                try:
                    is_dir = entry.is_dir()
                    size = None if is_dir else entry.stat().st_size
                except OSError:
                    continue
                entries.append({"name": entry.name, "path": str(folder / entry.name),
                                "kind": "directory" if is_dir else "file", "size": size})
    except PermissionError as error:
        raise LocalFileError(f"没有权限读取：{folder}") from error
    entries.sort(key=lambda item: (item["kind"] != "directory", item["name"].lower()))
    parent = folder.parent if folder.parent != folder else None
    return {
        "path": str(folder),
        "parent": str(parent) if parent else None,
        "home": str(Path.home()),
        "entries": entries[:_LIST_LIMIT],
        "truncated": len(entries) > _LIST_LIMIT,
    }


def search_workspace_files(workspace: str | None, query: str, *, offset: int = 0, limit: int = 50) -> dict:
    """Files under the working directory whose relative path contains every query term, nearest first."""
    if not workspace or not Path(workspace).is_dir():
        return {"items": [], "total": 0, "has_more": False}
    root = Path(workspace).resolve()
    terms = [term for term in query.lower().split() if term]
    matches: list[tuple[int, str]] = []
    scanned = 0
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(name for name in dirs if name not in _SKIP_DIRS and not name.startswith("."))
        base = Path(current)
        for name in sorted(files):
            scanned += 1
            if scanned > _SCAN_LIMIT:
                break
            relative = (base / name).relative_to(root).as_posix()
            haystack = relative.lower()
            if all(term in haystack for term in terms):
                matches.append((relative.count("/"), relative))
        if scanned > _SCAN_LIMIT:
            break
    matches.sort()
    page = matches[offset:offset + limit]
    items = [{
        "resource_type": "file", "resource_id": str(root / relative), "name": relative.rsplit("/", 1)[-1],
        "description": relative, "source": "", "reference_text": str(root / relative), "available": True,
    } for _, relative in page]
    return {"items": items, "total": len(matches), "has_more": offset + limit < len(matches)}
