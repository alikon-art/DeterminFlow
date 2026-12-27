"""会话 REST 路由，从 api_routes 原样搬出。"""

import asyncio
import copy
import json
import logging
from typing import Any

from fastapi import Body, HTTPException, Request, Response
from pydantic import BaseModel

from src.agent import session_access, turn_activity
from src.agent.session_access import SESSION_ACTION_UNSUPPORTED, access_session
from src.core.tool_images import read_tool_image
from src.core.tool_schema import provider_tool_schema
from src.core.utils import is_visible_to_frontend
from src.web.checkpoint_branch_routes import read_generic_session
from src.web.event_bus import event_bus

from .api_route_support import (
    _get_runtime_registry,
    _get_session_manager,
    _runtime_draining_response,
    _validate_requested_agent_type,
    web_principal,
)

from .api_router import router

logger = logging.getLogger("src.web.api_routes")

# ============ 请求模型 ============









class SendMessageRequest(BaseModel):

    message: str


class CreateMainSessionRequest(BaseModel):

    agent_type: str = "main"
    # A registered project's folder becomes the session's working directory.
    project_id: str | None = None
    # The new-session page sends this so the terminals opened there continue in the session.
    take_project_terminals: bool = False
    model_id: str | None = None
    reasoning_effort: str | None = None


class UpdateSessionModelRequest(BaseModel):

    model_id: str
    reasoning_effort: str | None = None

# ============ 会话 API ============



@router.get("/sessions")

async def list_sessions(request: Request):

    """获取所有会话列表"""

    sm = _get_session_manager(request)
    return {
        "sessions": sm.get_session_summaries(),
        "active_sub_count": sm.get_active_sub_count(),
        "main_session_id": sm.main_session_id,
    }





@router.get("/sessions/tree")

async def get_session_tree(request: Request, main_id: str | None = None):

    """获取会话树结构。传入 ?main_id= 返回指定 main 的子树，不传则返回所有 main 的树。"""

    sm = _get_session_manager(request)

    return sm.get_session_tree(main_id=main_id)





@router.get("/sessions/{session_id}/system-prompt")

async def get_session_system_prompt(session_id: str, request: Request):

    """获取指定会话当前有效的 LLM 入模上下文。"""

    sm = _get_session_manager(request)

    principal = web_principal(request)
    session = access_session(sm, session_id, principal=principal, check_entry=False)

    if not session:

        raise HTTPException(status_code=404, detail=f"未找到会话 {session_id}")
    if (await session_access.session_action_refresh_session_checkpoint_projection(
        sm, session_id, principal=principal)) is not SESSION_ACTION_UNSUPPORTED:
        session = access_session(sm, session_id, principal=principal, check_entry=False)
    else:
        refresh_checkpoint = getattr(session, "refresh_checkpoint_projection", None)
        if refresh_checkpoint is not None:
            await refresh_checkpoint(persist=False)



    from src.core.token_count import estimate_text_tokens



    # 工具列表（LLM 通过 bind_tools 看到的 tools schema）。
    tools_info = []

    for tool in session.tools:

        openai_tool_schema = provider_tool_schema(tool)
        function_schema = openai_tool_schema.get("function", {})
        tool_data = {
            "name": tool.name,
            "description": tool.description or "",
            "schema": openai_tool_schema,
        }

        # 使用与 bind_tools 相同的转换路径，避免把 InjectedToolArg
        # 等只供运行时使用、无法生成 JSON Schema 的字段暴露给检查面板。
        schema = function_schema.get("parameters", {})
        props = schema.get("properties", {})
        required = schema.get("required", [])

        from src.core.tool_schema import parameter_summary

        if props:

            tool_data["parameters"] = {

                k: parameter_summary(v, k in required)
                for k, v in props.items()

            }

        tools_info.append(tool_data)



    # 当前有效入模消息。与模型调用共用 lc_messages，不读取展示权威 record。
    model_messages = session.get_model_input_messages()

    # 消息统计

    msg_counts = {"system": 0, "user": 0, "assistant": 0, "tool": 0}

    for m in model_messages:

        role = m.get("type", m.get("role", ""))

        if role in msg_counts:

            msg_counts[role] += 1



    # Token 估算

    from src.core.token_count import estimate_messages_tokens as _estimate_messages

    token_model = getattr(session, "model_id", None)
    from src.session_runtime.inspection import inspected_system_prompt
    effective_prompt, prompt_fields = inspected_system_prompt(session)
    system_tokens = estimate_text_tokens(effective_prompt, token_model) if effective_prompt else 0

    messages_tokens = _estimate_messages(
        [m for m in model_messages if m.get("role") != "system"], token_model
    )
    tools_tokens = (
        estimate_text_tokens(
            json.dumps(
                [tool["schema"] for tool in tools_info],
                ensure_ascii=False,
                sort_keys=True,
            ),
            token_model,
        )
        if tools_info
        else 0
    )



    # 模型配置
    from src.core.model_manager import get_model_manager
    from src.config import MAX_CONTEXT_TOKENS, MAX_TOOL_ROUNDS
    model_manager = get_model_manager()
    # 优先使用会话自身的模型，否则使用动态默认。
    session_model = session.model_id or model_manager.get_default_model()
    effective_model_params = model_manager.get_default_params()
    effective_model_params.update(
        {
            key: value
            for key, value in session.model_params.items()
            if value is not None or key == "response_format"
        }
    )

    model_config = {
        "model": session_model or "",
        "temperature": effective_model_params.get("temperature", 0.7),
        "model_params": effective_model_params,
        "max_context_tokens": MAX_CONTEXT_TOKENS,
        "max_tool_rounds": MAX_TOOL_ROUNDS,
    }


    from src.cli_agent.session_factory import session_runtime_info
    runtime_info = session_runtime_info(session, registry=_get_runtime_registry(request))

    return {

        "session_id": session.session_id,

        "agent_type": session.agent_type,

        "system_prompt": effective_prompt,
        **prompt_fields,

        "runtime": runtime_info,

        "tools": tools_info,

        "tools_count": len(tools_info),

        "message_counts": msg_counts,

        "token_estimate": {

            "system_prompt": system_tokens,

            "messages": messages_tokens,

            "tools": tools_tokens,

            "total": system_tokens + messages_tokens + tools_tokens,

        },

        "model_config": model_config,

        "messages": model_messages,

        "context_scope": "current_effective",

    }





def _session_effective_proposals(session) -> list[dict]:
    from src.agent.session_proposals import effective_proposals

    return effective_proposals(session)


@router.get("/sessions/{session_id}")

async def get_session_detail(session_id: str, request: Request):

    """获取会话详情（含完整消息历史）"""

    sm = _get_session_manager(request)

    principal = web_principal(request)
    session = access_session(sm, session_id, principal=principal, check_entry=False)

    if not session:

        raise HTTPException(status_code=404, detail=f"未找到会话 {session_id}")
    if (await session_access.session_action_refresh_session_checkpoint_projection(
        sm, session_id, principal=principal)) is not SESSION_ACTION_UNSUPPORTED:
        session = access_session(sm, session_id, principal=principal, check_entry=False)
    else:
        refresh_checkpoint = getattr(session, "refresh_checkpoint_projection", None)
        if refresh_checkpoint is not None:
            await refresh_checkpoint(persist=False)

    wait_for_history_write = getattr(session, "wait_for_history_write", None)
    if wait_for_history_write is not None:
        await wait_for_history_write()

    visible_messages = [m for m in session.record if is_visible_to_frontend(m)]

    result = {

        "session_id": session.session_id,

        "type": session.session_type,

        "parent_id": session.parent_id,

        "status": session.status,

        "task": session.display_title,

        "system_prompt": session.system_prompt,

        "agent_type": session.agent_type,

        "created_at": session.created_at,

        "updated_at": session.updated_at,

        "messages": visible_messages,

        "message_count": len(visible_messages),

        "has_graph": session.compiled_graph is not None,

        "can_rehydrate": sm.can_rehydrate_session(session),

        "runtime_scope": session.runtime_scope,

        "model_id": session.model_id,

        "model_params": session.model_params,

        "origin_session_id": getattr(session, "origin_session_id", None),

        "origin_depth": int(getattr(session, "origin_depth", 0) or 0),

        "project_id": getattr(session, "project_id", None),

        "workspace_mode": getattr(session, "workspace_mode", None),

        "git_branch": getattr(session, "git_branch", None),

        "pending_input": copy.deepcopy(getattr(session, "pending_input", None)),

        "awaiting_reply": getattr(session, "awaiting_reply", False) is True,

        "task_plan": copy.deepcopy(getattr(session, "task_plan", []) or []),

        "proposals": _session_effective_proposals(session),

    }
    from src.cli_agent.session_factory import session_runtime_info
    if hasattr(session, "follow_up_snapshot"):
        result.update(session.follow_up_snapshot())
    result["runtime"] = session_runtime_info(session, registry=_get_runtime_registry(request))
    result["source"] = None
    forked_from = getattr(session, "forked_from", None)
    if forked_from:
        try:
            source = read_generic_session(request, forked_from["session_id"])
        except HTTPException:
            source = None
        title = source.display_title if source else None
        result["source"] = {**forked_from, "title": title, "available": source is not None}

    if session.workspace_path:
        result["workspace_path"] = session.workspace_path

    if session.token_usage:
        result["token_usage"] = session.token_usage

    last_error = getattr(session, "last_error", None)
    if last_error:
        result["last_error"] = last_error
    failed_turn = getattr(session, "failed_turn", None)
    if failed_turn:
        result["failed_turn"] = failed_turn
    result["failed_turns"] = copy.deepcopy(getattr(session, "failed_turns", []) or [])
    retrying_failure_id = getattr(session, "_retrying_failure_id", None)
    result["retrying_failure_id"] = (
        retrying_failure_id
        if isinstance(retrying_failure_id, str) and retrying_failure_id
        else None
    )
    if hasattr(session, "input_receipt_info"):
        result["input_receipts"] = session.input_receipt_info()

    return result


@router.get("/sessions/{session_id}/tool-images/{sha256}")
async def get_session_tool_image(session_id: str, sha256: str, request: Request):
    """按摘要取本会话工具返回的图片，供聊天记录显示。"""
    session = access_session(
        _get_session_manager(request), session_id, principal=web_principal(request), check_entry=False,
    )
    image = await asyncio.to_thread(read_tool_image, session_id, sha256) if session else None
    if image is None:
        raise HTTPException(status_code=404, detail="图片不存在或已清理")
    return Response(image.content, media_type=image.content_type, headers={
        "Cache-Control": "private, max-age=31536000, immutable",
        "X-Content-Type-Options": "nosniff",
    })


@router.post("/sessions/{session_id}/resume-checkpoint")
async def resume_session_checkpoint(session_id: str, request: Request):
    """显式恢复原生图；Workflow 会话由原 Task/Executor 拥有。"""
    from src.agent.session_checkpoint import CheckpointNotResumable
    from src.agent.input_receipt import InputNotReceivedError
    from src.session_runtime.errors import RuntimeUnavailableError
    manager = _get_session_manager(request)
    try:
        # Resuming continues an existing turn: counted for the drain, never refused.
        with turn_activity.user_turn(refuse_when_draining=False):
            result = await session_access.session_action_resume_checkpoint_session(
                manager, session_id, principal=web_principal(request),
            )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InputNotReceivedError as exc:
        raise HTTPException(status_code=409, detail={"code": exc.code, "message": str(exc),
                                                   "message_id": exc.message_id}) from exc
    except (CheckpointNotResumable, RuntimeUnavailableError) as exc:
        raise HTTPException(status_code=409, detail={"code": exc.code, "message": str(exc)}) from exc
    if not result.get("success"):
        raise HTTPException(status_code=409, detail=result)
    return result


async def _session_checkpoint_control(session_id: str, request: Request, *, stop: bool):
    from src.agent.session_checkpoint import CheckpointNotResumable
    manager = _get_session_manager(request)
    try:
        principal = web_principal(request)
        result = await (
            session_access.session_action_stop_checkpoint_session(manager, session_id, principal=principal)
            if stop
            else session_access.session_action_checkpoint_session_status(manager, session_id, principal=principal)
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except CheckpointNotResumable as error:
        raise HTTPException(status_code=409, detail={"code": error.code, "message": str(error)}) from error
    if not result.get("success"):
        raise HTTPException(status_code=409, detail=result)
    return result


@router.post("/sessions/{session_id}/stop-checkpoint")
async def stop_session_checkpoint(session_id: str, request: Request):
    return await _session_checkpoint_control(session_id, request, stop=True)


@router.get("/sessions/{session_id}/checkpoint-status")
async def session_checkpoint_status(session_id: str, request: Request):
    return await _session_checkpoint_control(session_id, request, stop=False)


@router.put("/sessions/{session_id}/model")
async def update_session_model(
    session_id: str,
    body: UpdateSessionModelRequest,
    request: Request,
):
    """切换交互 Main 会话的供应商、模型与推理强度。"""
    sm = _get_session_manager(request)
    result = await session_access.session_action_update_session_model(
        sm,
        session_id,
        principal=web_principal(request),
        model_id=body.model_id,
        reasoning_effort=body.reasoning_effort,
    )
    if not result["success"]:
        if result.get("code") == "runtime_unavailable":
            raise HTTPException(status_code=409, detail=result)
        status_code = 404 if "未找到会话" in result["message"] else 400
        raise HTTPException(status_code=status_code, detail=result["message"])
    return result





@router.post("/sessions/{session_id}/kill")

async def kill_session(session_id: str, request: Request):

    """终止子会话"""

    sm = _get_session_manager(request)

    result = await session_access.session_action_kill_session(sm, session_id, principal=web_principal(request))



    if result["success"]:

        await event_bus.emit_event({

            "type": "session_update",

            "action": "killed",

            "session_id": session_id,

        })



    return result


@router.post("/sessions/{session_id}/abort")

async def abort_session(session_id: str, request: Request):
    """中止会话的流式输出（主/子会话均可）"""
    sm = _get_session_manager(request)
    session = access_session(sm, session_id, principal=web_principal(request), check_entry=False)
    if not session:
        raise HTTPException(status_code=404, detail=f"未找到会话 {session_id}")
    result = await session.abort()
    return result


@router.post("/sessions/{session_id}/compress")

async def compress_session(session_id: str, request: Request):
    """手动触发会话的上下文压缩"""
    sm = _get_session_manager(request)
    session = access_session(sm, session_id, principal=web_principal(request), check_entry=False)
    if not session:
        raise HTTPException(status_code=404, detail=f"未找到会话 {session_id}")
    result = await session.compress()

    # 压缩成功后，通过 WebSocket 推送更新后的消息给前端
    if result.get("success"):
        serialized_messages = [
            m for m in session.record if is_visible_to_frontend(m)
        ]
        await event_bus.emit_chat({
            "type": "chain_end",
            "session_id": session_id,
            "messages": serialized_messages,
            "failed_turns": copy.deepcopy(getattr(session, "failed_turns", []) or []),
        })

    return result




@router.post("/sessions/message", include_in_schema=False)
@router.post("/sessions//message", include_in_schema=False)
async def send_without_session():
    """旧客户端省略路径中的会话 ID 时明确拒绝写入。"""
    raise HTTPException(status_code=400, detail={"code": "session_required", "message": "请指定目标会话"})


@router.post("/sessions/{session_id}/message")

async def send_to_session(session_id: str, body: SendMessageRequest, request: Request):

    """向任意会话发送消息（统一入口，不再限制为子会话）"""

    sm = _get_session_manager(request)

    from src.agent.session_stop import CheckpointStopping
    from src.agent.input_receipt import InputNotReceivedError
    from src.agent.checkpoint_branches import CheckpointBranchError
    try:
        with turn_activity.user_turn():
            result = await session_access.session_action_send_message_to_session(
                sm, session_id, body.message, principal=web_principal(request),
            )
        if result.get("success") is False and result.get("status_code"):
            raise HTTPException(status_code=result["status_code"], detail=result)
    except CheckpointBranchError as error:
        raise HTTPException(status_code=error.status_code,
            detail={"code": error.code, "message": str(error), **error.fields}) from error
    except PermissionError as error:
        raise HTTPException(status_code=403, detail={"code": "session_entry_forbidden", "message": str(error)}) from error
    except InputNotReceivedError as error:
        raise HTTPException(status_code=409, detail={"code": error.code, "message": str(error),
                                                   "message_id": error.message_id}) from error
    except CheckpointStopping as error:
        raise HTTPException(status_code=409, detail={"code": error.code, "message": str(error)}) from error
    except turn_activity.RuntimeDraining as error:
        raise _runtime_draining_response(error) from error

    return result


@router.post("/sessions/{session_id}/input/{request_id}")
async def submit_session_user_input(
    session_id: str,
    request_id: str,
    request: Request,
    payload: Any = Body(...),
):
    """提交用户输入请求（提问卡 / 选择卡）的回答或跳过。"""
    from src.core.user_input_manager import UserInputError, resolve_user_input_manager

    sm = _get_session_manager(request)
    session = access_session(sm, session_id, principal=web_principal(request), check_entry=False)
    user_input_mgr = (
        getattr(request.app.state, "user_input_manager", None)
        or resolve_user_input_manager(session, sm)
    )
    try:
        return await user_input_mgr.submit_input(session, request_id, payload)
    except UserInputError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail={"code": error.code, "message": error.message},
        ) from error


@router.post("/sessions/{session_id}/proposals/{proposal_id}/start")
async def start_session_proposal_route(
    session_id: str,
    proposal_id: str,
    request: Request,
):
    """从建议卡启动新的独立侧栏会话。"""
    from src.agent.session_proposals import ProposalError, start_session_proposal

    sm = _get_session_manager(request)
    access_session(sm, session_id, principal=web_principal(request), check_entry=False)
    storage_retention = getattr(request.app.state, "storage_retention", None)
    try:
        return await start_session_proposal(
            sm, session_id, proposal_id, storage_retention=storage_retention,
        )
    except ProposalError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail={"code": error.code, "message": error.message},
        ) from error


@router.post("/sessions/{session_id}/proposals/{proposal_id}/ignore")
async def ignore_session_proposal_route(
    session_id: str,
    proposal_id: str,
    request: Request,
):
    """忽略一条待处理会话建议。"""
    from src.agent.session_proposals import ProposalError, ignore_session_proposal

    sm = _get_session_manager(request)
    access_session(sm, session_id, principal=web_principal(request), check_entry=False)
    try:
        return await ignore_session_proposal(sm, session_id, proposal_id)
    except ProposalError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail={"code": error.code, "message": error.message},
        ) from error


@router.delete("/sessions/{session_id}")

async def delete_session(session_id: str, request: Request):

    """删除会话；删除历史 Main 时级联清理其会话树与 Workflow Task。"""

    sm = _get_session_manager(request)

    result = await session_access.session_action_delete_session(sm, session_id, principal=web_principal(request))

    if not result["success"]:

        status_code = 404 if "未找到" in result["message"] else 400

        raise HTTPException(status_code=status_code, detail=result["message"])

    return result





@router.get("/runtimes")
async def list_session_runtimes(request: Request):
    """会话运行时能力声明；后端门禁与前端置灰读同一份数据。"""
    from src.cli_agent.capabilities import describe_runtimes

    return {"runtimes": describe_runtimes(registry=_get_runtime_registry(request))}


def _take_project_terminals(sm, project_id: str, session_id: str, request: Request) -> None:
    from src.projects.scope import project_scope_id
    from src.terminal.manager import terminal_manager
    from src.terminal.session import TerminalError

    try:
        root = terminal_manager.resolve_root(sm, session_id, principal=web_principal(request))
    except TerminalError:
        return  # Terminals are off, or this session cannot own any: they stay with the project.
    terminal_manager.hand_over(project_scope_id(project_id), root.id)


@router.post("/sessions/main/new")
async def create_new_main_session(body: CreateMainSessionRequest, request: Request):
    """创建新的主会话，可指定 Agent 类型、模型与推理强度。"""
    if "agent_type" in body.model_fields_set:
        _validate_requested_agent_type(body.agent_type)
    sm = _get_session_manager(request)
    llm = getattr(request.app.state, "llm", None)
    workspace_path = None
    if body.project_id:
        from src.projects.store import ProjectError, get_project_store, normalize_project_path
        project = get_project_store().touch(body.project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="项目不存在")
        try:
            workspace_path = str(normalize_project_path(project.path))
        except ProjectError as error:
            raise HTTPException(status_code=400, detail=f"项目文件夹不可用：{error}") from error
    result = await sm.create_main_session(
        llm_client=llm,
        agent_type=body.agent_type,
        workspace_path=workspace_path,
        project_id=body.project_id,
        model_id=body.model_id,
        reasoning_effort=body.reasoning_effort,
    )
    if body.take_project_terminals and body.project_id and result.get("success"):
        _take_project_terminals(sm, body.project_id, result["session_id"], request)
    return result

