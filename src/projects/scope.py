"""A project as the owner of workspace views and terminals while its new session is still a draft.

The workspace and terminal routes take a session id. Before the first message there is none, so the same routes also
accept ``project:<id>``. Session ids are file names and never contain a colon, so the two cannot be confused.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.core.principal import Principal
from src.projects.store import get_project_store, normalize_project_path

_PREFIX = "project:"


@dataclass(frozen=True)
class ProjectScope:
    id: str
    workspace_path: str
    execution_target: str = "local"


def project_scope_id(project_id: str) -> str:
    return _PREFIX + project_id


def is_project_scope(scope_id: str) -> bool:
    return scope_id.startswith(_PREFIX)


def resolve_project_scope(scope_id: str, *, principal: Principal) -> ProjectScope | None:
    """The scope of a registered project, None when there is no such project or the caller is not the operator.

    Raises ``ProjectError`` when the project's folder cannot be used.
    """
    if principal.kind != "operator":
        return None
    project = get_project_store().get(scope_id.removeprefix(_PREFIX))
    return ProjectScope(scope_id, str(normalize_project_path(project.path))) if project else None
