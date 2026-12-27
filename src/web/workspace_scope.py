"""The workspace a request reads: a session's, or a project's while its new session is a draft."""
from __future__ import annotations

from fastapi import HTTPException, Request

from src.agent.session_access import access_session
from src.projects.scope import is_project_scope, resolve_project_scope
from src.projects.store import ProjectError
from src.web.principals import web_principal


def workspace_of(request: Request, scope_id: str):
    """The session or project scope behind ``scope_id``; it always has a ``workspace_path``."""
    principal = web_principal(request)
    if is_project_scope(scope_id):
        try:
            scope = resolve_project_scope(scope_id, principal=principal)
        except ProjectError as error:
            raise HTTPException(status_code=400, detail=f"项目文件夹不可用：{error}") from error
        if scope is None:
            raise HTTPException(status_code=404, detail="项目不存在")
        return scope
    session = access_session(request.app.state.session_manager, scope_id, principal=principal, check_entry=False)
    if not session:
        raise HTTPException(status_code=404, detail=f"未找到会话 {scope_id}")
    if not session.workspace_path:
        raise HTTPException(status_code=400, detail=f"会话 {scope_id} 没有 workspace")
    return session
