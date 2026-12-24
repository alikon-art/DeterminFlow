"""Core-only checkpoint branch APIs and existing generic-entry access guard."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, model_validator

from src.agent.checkpoint_branches import CheckpointBranchError
from src.agent.session_access import (
    access_session,
    session_action_fork_main_history,
    session_action_fork_session_checkpoint,
    session_action_list_session_checkpoint_branches,
    session_action_open_related_session,
    session_action_session_checkpoint_history,
    session_action_switch_session_checkpoint_branch,
)
from src.session_runtime.errors import RuntimeUnavailableError
from src.agent.checkpoint_branch_access import assert_branch_entry
from src.web.principals import web_principal

router = APIRouter()


async def guard_generic_session_entry(request: Request):
    """Authorize once and share the resolved Session within this request."""
    session_id = request.path_params.get("session_id")
    return read_generic_session(request, session_id) if session_id else None


def read_generic_session(request: Request, session_id: str):
    manager = getattr(request.app.state, "session_manager", None)
    session = access_session(manager, session_id, principal=web_principal(request), check_entry=False) if manager is not None else None
    if session is not None:
        try:
            assert_branch_entry(session)
        except (PermissionError, CheckpointBranchError) as error:
            raise HTTPException(status_code=403, detail={"code": "session_entry_forbidden", "message": str(error)}) from error
    return session


class LegacyForkCheckpointRequest(BaseModel):
    message_id: str | None = None
    user_index: int | None = Field(default=None, ge=1)
    new_content: str | None = None


class ForkCheckpointRequest(LegacyForkCheckpointRequest):
    restore_to_draft: bool | None = None
    through_message_id: str | None = None
    through_latest_answer: bool | None = None

    @model_validator(mode="before")
    @classmethod
    def validate_history_selector(cls, body):
        if not isinstance(body, dict):
            return body
        if "through_latest_answer" in body:
            valid = (body["through_latest_answer"] is True and not body.keys() & {
                "message_id", "user_index", "new_content", "restore_to_draft", "through_message_id"})
        elif "through_message_id" in body:
            valid = (isinstance(body["through_message_id"], str)
                     and not body.keys() & {"message_id", "user_index", "new_content", "restore_to_draft"})
        elif "restore_to_draft" in body:
            valid = (body["restore_to_draft"] is True and isinstance(body.get("message_id"), str)
                     and not body.keys() & {"user_index", "new_content"})
        else:
            return body
        if not valid:
            raise HTTPException(status_code=400, detail={
                "code": "invalid_fork_request", "message": "分叉请求的消息定位字段组合无效",
            })
        return body


class RewindRequest(BaseModel):
    message_id: str


class SwitchCheckpointRequest(BaseModel):
    branch_id: str


async def branch_result(awaitable):
    try:
        result = await awaitable
    except CheckpointBranchError as error:
        raise HTTPException(status_code=error.status_code, detail={"code": error.code, "message": str(error), **error.fields}) from error
    except RuntimeUnavailableError as error:
        raise HTTPException(status_code=409, detail={"code": error.code, "message": str(error)}) from error
    except PermissionError as error:
        raise HTTPException(status_code=403, detail={"code": "session_entry_forbidden", "message": str(error)}) from error
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except Exception as error:
        if getattr(error, "status_code", None):
            raise HTTPException(status_code=error.status_code, detail={"code": error.code, "message": str(error)}) from error
        raise
    if result.get("success") is False:
        raise HTTPException(status_code=result.get("status_code", 409), detail=result)
    return result


@router.get("/sessions/{session_id}/related-sessions")
@router.get("/sessions/{session_id}/checkpoint-branches")
async def checkpoint_branches(session_id: str, request: Request):
    return await branch_result(session_action_list_session_checkpoint_branches(
        request.app.state.session_manager, session_id, principal=web_principal(request)))


@router.get("/sessions/{session_id}/checkpoint-history")
async def checkpoint_history(session_id: str, request: Request, branch_id: str | None = None):
    return await branch_result(session_action_session_checkpoint_history(
        request.app.state.session_manager, session_id, branch_id, principal=web_principal(request)))


@router.post("/sessions/{session_id}/fork")
async def fork_checkpoint(session_id: str, body: ForkCheckpointRequest, request: Request):
    manager = request.app.state.session_manager
    principal = web_principal(request)
    if body.through_latest_answer:
        return await branch_result(session_action_fork_main_history(
            manager, session_id, None, principal=principal, through_answer=True))
    if body.through_message_id is not None:
        return await branch_result(session_action_fork_main_history(
            manager, session_id, body.through_message_id, principal=principal, through_answer=True))
    if body.restore_to_draft:
        return await branch_result(session_action_fork_main_history(
            manager, session_id, body.message_id, principal=principal, through_answer=False))
    return await legacy_fork_checkpoint(session_id, body, request)


@router.post("/sessions/{session_id}/checkpoint-branches")
async def legacy_fork_checkpoint(session_id: str, body: LegacyForkCheckpointRequest, request: Request):
    if body.message_id is None and body.user_index is None:
        raise HTTPException(status_code=422, detail={"code": "message_required"})
    return await branch_result(session_action_fork_session_checkpoint(
        request.app.state.session_manager, session_id, body.message_id, body.new_content,
        principal=web_principal(request), user_index=body.user_index))


@router.post("/sessions/{session_id}/rewind")
async def rewind_session(session_id: str, body: RewindRequest, request: Request):
    session = access_session(request.app.state.session_manager, session_id, principal=web_principal(request), check_entry=False)
    if session is None:
        raise HTTPException(status_code=404, detail="未找到会话")
    return await branch_result(session.rewind_history(body.message_id))


@router.post("/sessions/{session_id}/checkpoint-branches/switch")
async def switch_checkpoint(session_id: str, body: SwitchCheckpointRequest, request: Request):
    return await branch_result(session_action_switch_session_checkpoint_branch(
        request.app.state.session_manager, session_id, body.branch_id, principal=web_principal(request)))


@router.get("/sessions/{session_id}/related-sessions/{target_session_id}")
async def open_related_session(session_id: str, target_session_id: str, request: Request):
    return await branch_result(session_action_open_related_session(
        request.app.state.session_manager, session_id, target_session_id, principal=web_principal(request)))
