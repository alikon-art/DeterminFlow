"""工具桥的 DF 入口（设计文档 5.1）：仅回环、按会话令牌识别调用方。

列清单：会话已按原生规则解析的工具减去不桥接的组。
执行：先把调用上下文设为"来自这个会话"，再调用与原生相同的工具实例。
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from src.agent.session_access import access_session
from src.cli_agent.session_tokens import session_tokens
from src.cli_agent.tool_bridge_policy import MCP_SERVER_NAME, describe_bridged_tool
from src.core.principal import session_token_principal
from src.core.tool_images import load_tool_image_for_model, parse_tool_image_ref
from src.extension_api import TOOLS_IMAGES
from src.session.context import set_session_context, tool_call_context
from src.session_runtime.launch import BRIDGE_ROUTE_PREFIX

logger = logging.getLogger(__name__)

router = APIRouter(prefix=BRIDGE_ROUTE_PREFIX, tags=["cli-bridge"])


class BridgeCallRequest(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    call_id: str = ""


def _is_loopback(request: Request) -> bool:
    host = request.client.host if request.client else ""
    return host in {"127.0.0.1", "::1"} or host.startswith("127.")


def _bearer_token(request: Request) -> str:
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    return ""


def authorize_bridge_request(request: Request) -> Any:
    if not _is_loopback(request):
        raise HTTPException(status_code=403, detail="工具桥只接受本机回环连接")
    session_id = session_tokens.resolve(_bearer_token(request))
    if session_id is None:
        raise HTTPException(status_code=401, detail="会话令牌无效或已吊销")
    manager = getattr(request.app.state, "session_manager", None)
    session = access_session(manager, session_id, principal=session_token_principal(session_id), check_entry=False, hot_only=True) if manager is not None else None
    if session is None or session.session_id != session_id or session.delegate_runtime is None:
        raise HTTPException(status_code=403, detail="会话未在 CLI 委托运行时中运行")
    if session.termination_requested:
        raise HTTPException(status_code=403, detail={"code": "runtime_unavailable", "message": "会话已终止"})
    from src.session_runtime.errors import RuntimeUnavailableError
    try:
        session._delegate_host.check_provider()
    except RuntimeUnavailableError as error:
        raise HTTPException(status_code=403, detail={"code": error.code, "message": str(error)}) from error
    return session


def _session_context_fields(session: Any) -> dict[str, Any]:
    """与 AgentSession._invoke_graph_once 写入的最小上下文契约一致。"""
    return {
        "session": session,
        "session_id": session.session_id,
        "session_type": session.session_type,
        "runtime_scope": session.runtime_scope,
        "workspace_path": session.workspace_path or "",
        "parent_id": session.parent_id,
        "agent_type": session.agent_type,
        "workflow_id": session.workflow_id or "",
        "task_id": session.task_id or "",
        "lifecycle_profile": session.lifecycle_profile,
        "resource_owner": session.resource_owner,
        "external_ref": session.external_ref,
        "scope_hash": session.scope_hash,
        "model_id": session.model_id,
        "on_node_complete": None,
        "on_reject_upstream": None,
    }


async def _result_images(session: Any, content: str) -> list[dict[str, str]]:
    """结果引用的本会话图片。运行时没有声明能收图或图片读不到时为空，文字照常返回。"""
    ref = parse_tool_image_ref(content)
    if ref is None or not session._delegate_host.declares(TOOLS_IMAGES):
        return []
    try:
        loaded = await load_tool_image_for_model(ref)
    except Exception:
        # 工具已经执行完，取图失败不能让整次调用看起来失败。
        logger.warning("会话 %s 的工具图片读取失败", session.session_id, exc_info=True)
        return []
    if isinstance(loaded, dict):
        return []
    data, mime_type = loaded
    return [{"data": base64.b64encode(data).decode("ascii"), "mime_type": mime_type}]


async def execute_bridged_tool(
    session: Any,
    name: str,
    arguments: dict[str, Any] | None,
    *,
    call_id: str = "",
) -> dict[str, Any]:
    tool = next((item for item in session.delegate_bridge_tools if item.name == name), None)
    if tool is None:
        return {"content": f"工具不可用: {name}", "is_error": True}
    call_id = call_id or uuid.uuid4().hex
    # 即使调用抛错，也可能已经产生副作用，整轮不能直接重试。
    session._active_turn_tool_started = True
    set_session_context(**_session_context_fields(session))
    with tool_call_context(call_id, tool_name=name):
        try:
            result = await tool.ainvoke(dict(arguments or {}))
        except Exception as exc:
            logger.warning("桥工具 %s 执行失败: session=%s", name, session.session_id, exc_info=True)
            return {"content": f"工具执行失败: {exc}", "is_error": True}
    session.delegate_bridge_calls.append(name)
    content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
    if name == "send_message":
        from src.core.tool_outcome import tool_result_status
        if tool_result_status(content) == "completed":
            from src.agent.session_turn_notice import resolve_message_target
            target_id = resolve_message_target((arguments or {}).get("session_id"), session.parent_id)
            if target_id:
                session.delegate_bridge_send_targets.add(target_id)
    images = await _result_images(session, content)
    return {"content": content, "is_error": False, **({"images": images} if images else {})}


@router.get("/tools")
async def list_bridged_tools(request: Request):
    session = authorize_bridge_request(request)
    return {
        "server": MCP_SERVER_NAME,
        "session_id": session.session_id,
        "tools": [describe_bridged_tool(tool) for tool in session.delegate_bridge_tools],
    }


_DISCONNECT_POLL_INTERVAL = 0.05


@router.post("/call")
async def call_bridged_tool(body: BridgeCallRequest, request: Request):
    from src.core.user_input_manager import resolve_user_input_manager

    session = authorize_bridge_request(request)
    call_id = body.call_id or uuid.uuid4().hex
    manager = getattr(request.app.state, "session_manager", None)
    user_input_mgr = resolve_user_input_manager(session, manager)

    tool_task = asyncio.create_task(
        execute_bridged_tool(session, body.name, body.arguments, call_id=call_id)
    )
    try:
        while not tool_task.done():
            await asyncio.wait({tool_task}, timeout=_DISCONNECT_POLL_INTERVAL)
            if tool_task.done():
                break
            if await request.is_disconnected():
                # 客户端连接已断开 -> 取消工具协程，由 UserInputManager 转为 deferred 或补投答案
                tool_task.cancel()
                await asyncio.gather(tool_task, return_exceptions=True)
                await user_input_mgr.fallback_deliver_for_call(call_id)
                return {"content": "客户端连接已断开", "is_error": True}

        result = tool_task.result()
        if await request.is_disconnected():
            await user_input_mgr.fallback_deliver_for_call(call_id)
            return {"content": "客户端连接已断开", "is_error": True}
        user_input_mgr.mark_call_delivered(call_id)
        if parse_tool_image_ref(result["content"]) is not None:
            session._delegate_host.remember_image_result(body.name, result["content"])
        return result
    except asyncio.CancelledError:
        if not tool_task.done():
            tool_task.cancel()
        await asyncio.gather(tool_task, return_exceptions=True)
        await asyncio.shield(user_input_mgr.fallback_deliver_for_call(call_id))
        raise
