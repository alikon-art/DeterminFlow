"""Read-only, session-aware resource discovery for @ mentions."""

from typing import Literal
from urllib.parse import unquote

from fastapi import APIRouter, HTTPException, Query, Request, Depends
from src.web.checkpoint_branch_routes import guard_generic_session_entry

from src.projects.files import search_workspace_files
from src.resources.mentions import list_mention_resources
from src.web.resource_metadata import with_resource_access

router = APIRouter(prefix="/api", tags=["resource-mentions"], dependencies=[Depends(guard_generic_session_entry)])
# "file" searches the session's working directory; the others are DF resources.
ResourceType = Literal["prompt", "agent", "skill", "rule", "workflow", "session", "file"]


@router.get("/sessions/{session_id}/mention-resources")
async def get_mention_resources(
    session_id: str,
    request: Request,
    resource_type: ResourceType,
    session=Depends(guard_generic_session_entry),
    q: str = Query(default="", max_length=256),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
):
    state = request.app.state
    if session is None:
        raise HTTPException(status_code=404, detail="未找到当前会话")
    if resource_type == "file":
        return search_workspace_files(getattr(session, "workspace_path", None), q, offset=offset, limit=limit)
    result = list_mention_resources(
        resource_type, state, session, query=q, offset=offset, limit=limit,
    )
    if resource_type in {"agent", "prompt", "skill", "rule"}:
        manager_name = "agent_config_manager" if resource_type == "agent" else f"{resource_type}_manager"
        section = "agents" if resource_type in {"agent", "prompt"} else f"{resource_type}s"
        items = {(unquote(item["resource_id"]) if resource_type == "prompt" else item["resource_id"]): item
                 for item in result["items"]}
        result["items"] = list(with_resource_access(
            items, getattr(state, manager_name, None), f"{resource_type}s", section,
        ).values())
    return result
