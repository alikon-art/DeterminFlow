"""Session menu actions on a conversation: rename, pin and archive now.

They share the access rule of ``DELETE /sessions/{id}``: the API router's
session entry guard, and no plugin write token.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, StrictBool, StrictStr, model_validator

from src.agent.session_access import session_action_update_session_meta
from src.agent.session_meta import UNCHANGED, SessionMetaError
from src.web.principals import web_principal

router = APIRouter()


class UpdateSessionRequest(BaseModel):
    title: StrictStr | None = None
    pinned: StrictBool | None = None

    @model_validator(mode="after")
    def require_change(self):
        if "title" not in self.model_fields_set and self.pinned is None:
            raise ValueError("请提供 title 或 pinned")
        return self


@router.patch("/sessions/{session_id}")
async def update_session(session_id: str, body: UpdateSessionRequest, request: Request):
    """Rename (an empty title restores the automatic one) or pin a conversation."""
    manager = request.app.state.session_manager
    try:
        return await session_action_update_session_meta(
            manager, session_id, principal=web_principal(request),
            title=body.title if "title" in body.model_fields_set else UNCHANGED, pinned=body.pinned)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except SessionMetaError as error:
        raise HTTPException(status_code=error.status_code,
                            detail={"code": error.code, "message": str(error)}) from error


@router.post("/sessions/{session_id}/archive")
async def archive_session(session_id: str, request: Request):
    """Archive the conversation now; it is restored from the storage settings' archive list."""
    from src.storage_retention.service import ArchiveRefused

    service = getattr(request.app.state, "storage_retention", None)
    if service is None:
        raise HTTPException(status_code=503, detail="存储管理不可用")
    try:
        return await service.archive_now(session_id, principal=web_principal(request))
    except LookupError as error:
        raise HTTPException(status_code=404, detail=f"未找到会话 {session_id}") from error
    except ArchiveRefused as error:
        raise HTTPException(status_code=409, detail={"code": error.code, "message": str(error)}) from error
