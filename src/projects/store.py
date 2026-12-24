"""Projects: a named local folder used as a new session's default working directory.

A project is only a registration. Its path is its identity, one registration per folder;
removing a project forgets the registration and never touches the folder or its sessions.
The list is small and lives in one JSON file under the data directory.
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import src.config as config

_FILE_NAME = "projects.json"
_NAME_MAX = 80


class ProjectError(ValueError):
    """A request that cannot be applied, with a message for the user."""


@dataclass(frozen=True)
class Project:
    id: str
    name: str
    path: str
    created_at: str
    last_used_at: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_project_path(raw: str) -> Path:
    """The folder a user typed or picked, as an absolute real path; it must exist and be a directory."""
    text = (raw or "").strip()
    if not text:
        raise ProjectError("请填写文件夹路径")
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise ProjectError("请填写完整路径，例如 ~/code/my-app")
    try:
        resolved = path.resolve(strict=True)
    except (FileNotFoundError, OSError) as error:
        raise ProjectError(f"找不到文件夹：{text}") from error
    if not resolved.is_dir():
        raise ProjectError(f"不是文件夹：{text}")
    return resolved


def _clean_name(name: str | None, path: Path) -> str:
    value = " ".join((name or "").split()) or path.name or str(path)
    return value[:_NAME_MAX]


class ProjectStore:
    def __init__(self, data_dir: Path | None = None):
        self._file = (data_dir or config.DATA_DIR) / _FILE_NAME
        self._lock = threading.Lock()

    def _read(self) -> list[Project]:
        try:
            raw = json.loads(self._file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, json.JSONDecodeError) as error:
            raise ProjectError("项目列表文件无法读取") from error
        items = raw.get("projects", []) if isinstance(raw, dict) else []
        return [Project(**{key: str(item.get(key, "")) for key in Project.__dataclass_fields__})
                for item in items if isinstance(item, dict) and item.get("id") and item.get("path")]

    def _write(self, projects: list[Project]) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._file.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps({"version": 1, "projects": [asdict(item) for item in projects]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, self._file)

    def list(self) -> list[Project]:
        with self._lock:
            return sorted(self._read(), key=lambda item: item.last_used_at, reverse=True)

    def get(self, project_id: str) -> Project | None:
        with self._lock:
            return next((item for item in self._read() if item.id == project_id), None)

    def add(self, path: str, name: str | None = None) -> Project:
        """Register a folder; adding an already registered folder returns that project."""
        folder = normalize_project_path(path)
        with self._lock:
            projects = self._read()
            existing = next((item for item in projects if item.path == str(folder)), None)
            if existing:
                return existing
            now = _now()
            project = Project(id=uuid.uuid4().hex[:12], name=_clean_name(name, folder), path=str(folder),
                              created_at=now, last_used_at=now)
            self._write([*projects, project])
            return project

    def rename(self, project_id: str, name: str) -> Project:
        with self._lock:
            projects = self._read()
            index = next((i for i, item in enumerate(projects) if item.id == project_id), None)
            if index is None:
                raise ProjectError("项目不存在")
            cleaned = " ".join((name or "").split())[:_NAME_MAX]
            if not cleaned:
                raise ProjectError("请填写项目名称")
            projects[index] = Project(**{**asdict(projects[index]), "name": cleaned})
            self._write(projects)
            return projects[index]

    def remove(self, project_id: str) -> bool:
        """Forget the registration only; the folder and its sessions stay as they are."""
        with self._lock:
            projects = self._read()
            kept = [item for item in projects if item.id != project_id]
            if len(kept) == len(projects):
                return False
            self._write(kept)
            return True

    def touch(self, project_id: str) -> Project | None:
        """Mark a project used now (it sorts first) and return it."""
        with self._lock:
            projects = self._read()
            index = next((i for i, item in enumerate(projects) if item.id == project_id), None)
            if index is None:
                return None
            projects[index] = Project(**{**asdict(projects[index]), "last_used_at": _now()})
            self._write(projects)
            return projects[index]


def read_git_branch(folder: str) -> str | None:
    """Current branch of a checkout, read from .git without running git; None outside a repository or when detached."""
    root = Path(folder)
    marker = root / ".git"
    try:
        if marker.is_file():
            # A worktree or submodule: ".git" holds "gitdir: <path>".
            content = marker.read_text(encoding="utf-8").strip()
            if not content.startswith("gitdir:"):
                return None
            git_dir = Path(content.split(":", 1)[1].strip())
            if not git_dir.is_absolute():
                git_dir = (root / git_dir).resolve()
        elif marker.is_dir():
            git_dir = marker
        else:
            return None
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    prefix = "ref: refs/heads/"
    return head[len(prefix):] if head.startswith(prefix) else None


_store: ProjectStore | None = None


def get_project_store() -> ProjectStore:
    global _store
    if _store is None:
        _store = ProjectStore()
    return _store
