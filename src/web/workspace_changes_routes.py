"""Uncommitted Git changes of a session's workspace for the chat workspace panel."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from src.agent.session_access import access_session
from src.core.execution.resolver import execution_environment_for_session
from src.projects.git_changes import GitChangesError
from src.web.principals import web_principal

router = APIRouter(prefix="/api", tags=["workspace"])


def _session_of(request: Request, session_id: str):
    session = access_session(
        request.app.state.session_manager,
        session_id,
        principal=web_principal(request),
        check_entry=False,
    )
    if not session:
        raise HTTPException(status_code=404, detail=f"未找到会话 {session_id}")
    if not session.workspace_path:
        raise HTTPException(status_code=400, detail=f"会话 {session_id} 没有 workspace")
    return session


@router.get("/workspace/{session_id}/changes")
async def get_workspace_changes(session_id: str, request: Request):
    session = _session_of(request, session_id)
    environment = execution_environment_for_session(session)
    try:
        return await environment.git_changes(session.workspace_path)
    except GitChangesError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error


@router.get("/workspace/{session_id}/changes/diff")
async def get_workspace_change_diff(session_id: str, path: str, request: Request):
    session = _session_of(request, session_id)
    workspace = session.workspace_path
    # Always confined to the workspace, whatever the agent tools' path sandbox setting is.
    root = Path(workspace).resolve()
    if Path(path).is_absolute() or not (root / path).resolve().is_relative_to(root):
        raise HTTPException(status_code=403, detail=f"路径不在工作区内: {path}")
    environment = execution_environment_for_session(session)
    try:
        return await environment.git_file_diff(workspace, path)
    except GitChangesError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
