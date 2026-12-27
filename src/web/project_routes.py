"""Projects and local folder listing for the composer."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from src.projects.files import LocalFileError, list_local_dir
from src.projects.scope import project_scope_id
from src.projects.store import Project, ProjectError, get_project_store, read_git_branch

router = APIRouter(prefix="/api", tags=["projects"])


class CreateProjectRequest(BaseModel):
    path: str
    name: str | None = None


class RenameProjectRequest(BaseModel):
    name: str


def project_view(project: Project) -> dict:
    exists = Path(project.path).is_dir()
    return {
        "id": project.id, "name": project.name, "path": project.path,
        "created_at": project.created_at, "last_used_at": project.last_used_at,
        "exists": exists, "branch": read_git_branch(project.path) if exists else None,
    }


@router.get("/projects")
async def list_projects():
    try:
        return {"projects": [project_view(item) for item in get_project_store().list()]}
    except ProjectError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@router.post("/projects")
async def create_project(body: CreateProjectRequest):
    try:
        return project_view(get_project_store().add(body.path, body.name))
    except ProjectError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.patch("/projects/{project_id}")
async def rename_project(project_id: str, body: RenameProjectRequest):
    try:
        return project_view(get_project_store().rename(project_id, body.name))
    except ProjectError as error:
        raise HTTPException(status_code=404 if "不存在" in str(error) else 400, detail=str(error)) from error


@router.delete("/projects/{project_id}")
async def remove_project(project_id: str):
    """Forget the project and close the terminals its unsent draft left; its folder and sessions are left untouched."""
    from src.terminal.manager import terminal_manager

    scope_id = project_scope_id(project_id)
    with terminal_manager.block_root(scope_id):
        await terminal_manager.close_root(scope_id)
        if not get_project_store().remove(project_id):
            raise HTTPException(status_code=404, detail="项目不存在")
    return {"success": True}


@router.get("/local-files")
async def get_local_files(path: str = Query(default="", max_length=4096), show_hidden: bool = False):
    try:
        return list_local_dir(path, show_hidden=show_hidden)
    except LocalFileError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
