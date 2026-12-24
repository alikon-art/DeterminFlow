"""
WebSocket 处理模块 - 实现对话流式推送和系统事件广播

两个 WebSocket 端点：
- /ws/chat: 对话通道，接收用户消息，委托 session.send_message() 处理，推送流式事件
- /ws/events: 事件通道，推送会话状态变更、子会话通知等系统事件

消息处理改为后台任务 + event_bus 推送，支持多 session 并发通信。
"""
import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
import json
import logging
import uuid

from fastapi import WebSocket, WebSocketDisconnect

from src.agent import session_access, turn_activity
from src.agent.session_follow_ups import (
    FOLLOW_UP_COMMANDS, FOLLOW_UP_ERRORS, FOLLOW_UP_EVENTS, follow_ups_available,
)
from src.agent.checkpoint_branches import CheckpointBranchError
from src.agent.session_access import SESSION_ACTION_UNSUPPORTED, access_session
from src.core.conversation_feed import build_conversation_snapshot
from src.core.principal import OPERATOR, Principal
from src.session_runtime.errors import RuntimeUnavailableError
from src.web.event_bus import event_bus
from src.web.principals import web_principal
from src.core.utils import is_visible_to_frontend
from src.core.message_attachments import (
    validate_message_attachments as _validate_message_attachments,
)

logger = logging.getLogger(__name__)

_BRANCH_COMMANDS = {
    "checkpoint_branches", "related_sessions", "checkpoint_history",
    "fork_checkpoint", "switch_checkpoint_branch", "open_related_session",
}
_CHAT_SESSION_COMMANDS = _BRANCH_COMMANDS | FOLLOW_UP_COMMANDS | {
    "message", "edit_message", "rewind_and_send", "retry_turn", "resume_checkpoint", "stop_checkpoint",
    "checkpoint_status", "diagnose_content_safety",
}

# ============ 后台消息处理 ============

def _build_session_snapshot(session, *, bus=event_bus) -> dict:
    """构造一次权威会话快照，包括空历史和当前生成草稿。"""
    from src.agent.checkpoint_branch_access import assert_branch_entry
    assert_branch_entry(session)
    return build_conversation_snapshot(session, sequencer=bus)


def _build_unavailable_snapshot(session_id: str, *, bus=event_bus) -> dict:
    """显式目标不存在时返回空快照，禁止错误回退到其他主会话。"""
    if session_id:
        bus.clear_session(session_id)
    return {
        "type": "snapshot",
        "session_id": session_id,
        "messages": [],
        "status": "error" if session_id else "idle",
        "revision": 0,
        "active_stream": None,
        **({"error": f"未找到会话 {session_id}"} if session_id else {}),
    }


async def publish_history_snapshot(session) -> int:
    manager = getattr(session, "_checkpoint_manager", None)
    if manager is not None:
        manager._signal_session_update(session.session_id)
    revision = event_bus.advance_session_revision(session.session_id)
    await event_bus.emit_chat(_build_session_snapshot(session, bus=event_bus))
    return revision


def _resolve_session_snapshot(
    session_mgr,
    session_id: str | None,
    *,
    bus=event_bus,
    principal: Principal = OPERATOR,
) -> dict:
    """按明确 session_id 解析快照。"""
    if session_id:
        session = access_session(session_mgr, session_id, principal=principal, check_entry=False)
        if session is None:
            return _build_unavailable_snapshot(session_id, bus=bus)
        return _build_session_snapshot(session, bus=bus)

    return _build_unavailable_snapshot("", bus=bus)


async def _refresh_snapshot_checkpoint(session_mgr, session_id, *, principal: Principal = OPERATOR):
    session = access_session(session_mgr, session_id, principal=principal, check_entry=False) if session_id else None
    if session is not None and (await session_access.session_action_refresh_session_checkpoint_projection(
        session_mgr, session.session_id, principal=principal)) is not SESSION_ACTION_UNSUPPORTED:
        session = access_session(session_mgr, session_id, principal=principal, check_entry=False)
    else:
        reconcile = getattr(session, "reconcile_follow_ups", None)
        if reconcile is not None:
            await reconcile()
        refresh = getattr(session, "refresh_checkpoint_projection", None)
        if refresh is not None and not getattr(session, "_follow_up_reconciling", False):
            await refresh(persist=False)
    wait_for_history_write = getattr(session, "wait_for_history_write", None)
    if wait_for_history_write is not None:
        await wait_for_history_write()


async def _process_checkpoint_resume(session_mgr, session_id, *, principal: Principal = OPERATOR):
    try:
        result = await session_access.session_action_resume_checkpoint_session(session_mgr, session_id, principal=principal)
        if not result.get("success"):
            await event_bus.emit_chat({"type": "error", "session_id": session_id,
                                       "terminal": False, **result})
    except Exception as exc:
        from src.agent.session_checkpoint import CheckpointNotResumable, CheckpointResumeRequired
        from src.agent.input_receipt import InputNotReceivedError
        from src.agent.invocation_events import public_stream_error
        from src.session_runtime.errors import RuntimeUnavailableError
        if getattr(exc, "code", None) == "checkpoint_unavailable":
            error = {"code": "checkpoint_unavailable", "message": "会话检查点存储暂不可用"}
        elif isinstance(exc, InputNotReceivedError):
            error = {"code": exc.code, "message": str(exc), "message_id": exc.message_id}
        elif isinstance(exc, (CheckpointNotResumable, CheckpointResumeRequired, RuntimeUnavailableError)):
            error = {"code": exc.code, "message": str(exc)}
        else:
            error = public_stream_error()
        await event_bus.emit_chat({
            "type": "error", "session_id": session_id, "terminal": False,
            **error,
        })

async def _validate_session(
    session_mgr,
    session_id: str,
    action_label: str,
    *,
    session=None,
    principal: Principal = OPERATOR,
):
    """通用会话前置校验：存在性、graph 初始化、状态检查。

    返回 (session, None) 校验通过；返回 (None, error_dict) 校验失败。
    """
    session = session or access_session(session_mgr, session_id, principal=principal, check_entry=False)
    if not session:
        return None, {"type": "error", "message": f"未找到会话 {session_id}", "session_id": session_id, "terminal": False}
    if getattr(session, "checkpoint_stopping", False):
        return None, {"type": "error", "code": "checkpoint_stopping", "message": "会话正在停止，等待实际工具退出", "session_id": session_id, "terminal": False}
    if session.compiled_graph is None:
        return None, {"type": "error", "message": f"会话 {session_id} Graph 未初始化", "session_id": session_id, "terminal": False}
    if session.status == "error":
        return None, {"type": "error", "message": f"会话 {session_id} 状态为 error，无法{action_label}", "session_id": session_id, "terminal": False}
    if session.status == "streaming" or session.invocation_active:
        return None, {"type": "error", "message": f"会话 {session_id} 正在处理中，请稍后再试", "session_id": session_id, "terminal": False}
    return session, None


@asynccontextmanager
async def _session_runtime(session_mgr, session_id: str, *, principal: Principal = OPERATOR):
    """使用统一恢复边界；轻量测试替身继续走既有查询协议。"""
    active = access_session(session_mgr, session_id, principal=principal, check_entry=False)
    if getattr(active, "checkpoint_stopping", False):
        yield active
        return
    async with session_access.session_action_session_runtime(session_mgr, session_id, principal=principal) as session:
        yield session


def _make_stream_callback(session_id: str, session):
    """构造流式事件回调：chat 通道推送 token/tool 事件，events 通道推送状态变更。"""
    async def callback(event: dict):
        event["session_id"] = session_id
        event_type = event.get("type", "")
        if event_type == "stream_end":
            from src.agent.invocation_events import forward_stream_end
            await forward_stream_end(event_bus, session_id, session, event)
            return
        if event_type in FOLLOW_UP_EVENTS or event_type in ("stream_start", "stream_end", "token", "reasoning_token",
                          "tool_call_delta", "error", "tool_start", "tool_end",
                          "llm_usage", "input_receipt"):
            await event_bus.emit_chat(event)
        if event_type == "stream_start":
            await event_bus.emit_event({
                "type": "session_update", "action": "status_changed",
                "session_id": session_id, "status": "streaming",
            })
        elif event_type == "error" and event.get("terminal") is not False:
            await event_bus.emit_event({
                "type": "session_update", "action": "status_changed",
                "session_id": session_id, "status": session.status,
            })
    return callback


async def _execute_with_events(session, session_id: str, action_coro, action_label: str):
    """执行与保存；结束事件由 Session 的调用作用域统一发出。"""
    from datetime import datetime, timezone

    try:
        await action_coro
    except asyncio.CancelledError:
        logger.info("会话 %s %s后台任务被取消", session_id, action_label)
    except Exception as e:
        if getattr(e, "code", None) == "input_not_received":
            logger.error("Session preparation rejected | session_id=%s | code=%s | message_id=%s",
                         session_id, e.code, e.message_id)
        else:
            logger.error(f"会话 {session_id} {action_label}失败: {e}", exc_info=True)
        if getattr(session, "_handled_invocation_error", None) is e:
            return
        from src.session_runtime.errors import RuntimeUnavailableError
        if isinstance(e, RuntimeUnavailableError):
            await event_bus.emit_chat({
                "type": "error", "code": e.code, "message": str(e),
                "session_id": session_id, "terminal": False,
            })
            return
        if (
            getattr(session, "session_type", "") == "main"
            and getattr(session, "runtime_scope", "interactive") == "interactive"
        ):
            session.status = "running"
            await event_bus.emit_chat({
                "type": "error",
                "message": f"{action_label}失败，请重试",
                "session_id": session_id,
                "terminal": False,
            })
            return
        terminal_already_emitted = session.status == "error"
        session.status = "error"
        if not terminal_already_emitted:
            error_message = session._record_terminal_error(e)
            await event_bus.emit_chat({
                "type": "error",
                "message": error_message,
                "session_id": session_id,
                "terminal": True,
                "messages": [
                    message for message in session.record
                    if is_visible_to_frontend(message)
                ],
            })
    finally:
        session.updated_at = datetime.now(timezone.utc).isoformat()
        await session.async_save()


async def _process_session_message(
    session_mgr,
    session_id: str,
    content: str,
    attachments: list[dict[str, str]] | None = None,
    response_callback=None,
    *,
    principal: Principal = OPERATOR,
):
    """后台任务：处理会话消息并通过 event_bus 推送所有事件。"""
    try:
        result = await session_access.session_action_fork_workflow_message(
            session_mgr, session_id, content, principal=principal, attachments=attachments)
        if result is not None:
            emit = response_callback or event_bus.emit_chat
            if not result.get("success"):
                await emit({"type": "error", "session_id": session_id, "terminal": False, **result})
            else:
                await emit({"type": "checkpoint_branch", "session_id": session_id, **result})
            return
        async with _session_runtime(session_mgr, session_id, principal=principal) as runtime_session:
            session, err = await _validate_session(
                session_mgr,
                session_id,
                "发送消息",
                session=runtime_session,
                principal=principal,
            )
            if err:
                await event_bus.emit_chat(err)
                return
            callback = _make_stream_callback(session_id, session)
            await _execute_with_events(
                session, session_id,
                session.send_message(
                    content=content,
                    event_callback=callback,
                    source="human",
                    attachments=attachments,
                ),
                action_label="处理消息",
            )
    except Exception as exc:
        if isinstance(exc, PermissionError) or getattr(exc, "code", None) is not None:
            await (response_callback or event_bus.emit_chat)({"type": "error", "session_id": session_id, "terminal": False,
                "code": getattr(exc, "code", "session_entry_forbidden"), "message": str(exc), **getattr(exc, "fields", {})})
            return
        logger.error("会话 %s 按需恢复失败: %s", session_id, exc, exc_info=True)
        await event_bus.emit_chat({
            "type": "error",
            "message": "会话恢复失败，请检查 Agent 和模型配置后重试",
            "session_id": session_id,
            "terminal": False,
        })


def _follow_up_error(session_id, code, client_ref, *, blocked=None):
    return {"type": "error", "session_id": session_id, "code": code,
            "message": FOLLOW_UP_ERRORS[code], "client_ref": client_ref if isinstance(client_ref, str) else None,
            "terminal": False, **({"blocked": blocked} if blocked else {})}


async def _process_follow_up_command(ws, session, session_id, command, data):
    client_ref = data.get("client_ref")
    if not follow_ups_available(session):
        await _safe_send(ws, _follow_up_error(session_id, "follow_up_unavailable", client_ref))
        return
    from src.agent.checkpoint_branch_access import assert_branch_entry
    try:
        assert_branch_entry(session)
    except (PermissionError, RuntimeError):
        await _safe_send(ws, _follow_up_error(session_id, "follow_up_unavailable", client_ref))
        return
    try:
        result = await session.apply_follow_up_command(command, data)
    except turn_activity.RuntimeDraining as error:
        await _safe_send(ws, {"type": "error", "code": error.code, "message": str(error),
                              "terminal": False, "session_id": session_id})
        return
    except Exception:
        logger.exception("会话跟进命令保存失败: %s", session_id)
        # The write may still be durable. Keep the sender on the resync path
        # instead of issuing a rejection that would invite a duplicate send.
        await _safe_send(ws, _follow_up_error(session_id, "follow_up_blocked", None,
                                             blocked="reconciling"))
        return
    outcome = result["outcome"]
    if result["client_ref"] is not None:
        await _safe_send(ws, {"type": "follow_up_result", "session_id": session_id, **result})
    if outcome == "withdrawn":
        await _safe_send(ws, {"type": "follow_up_withdrawn", "session_id": session_id,
                              **{key: result[key] for key in ("client_ref", "follow_up_id", "content", "attachments")}})
    elif outcome in FOLLOW_UP_ERRORS:
        snapshot = session.follow_up_snapshot()
        if command == "follow_up_resume":
            await _safe_send(ws, {"type": "follow_ups", "session_id": session_id,
                                  "items": snapshot["follow_ups"], "paused": snapshot["follow_ups_paused"],
                                  "blocked": snapshot["follow_ups_blocked"], "version": snapshot["follow_ups_version"]})
        await _safe_send(ws, _follow_up_error(session_id, outcome, client_ref,
                                             blocked=snapshot["follow_ups_blocked"]))


async def _process_edit_message(session_mgr, session_id: str, message_id: str, new_content: str,
                                *, response_callback=None, principal: Principal = OPERATOR):
    """Edit via the same history transaction as HTTP rewind."""
    emit = response_callback or event_bus.emit_chat
    session = access_session(session_mgr, session_id, principal=principal, check_entry=False)
    if session is None:
        await emit({"type": "error", "session_id": session_id, "terminal": False,
                    "code": "message_not_found", "message": "未找到会话"})
        return
    terminal_sent = False
    callback = _make_stream_callback(session_id, session)

    async def emit_stream(event):
        nonlocal terminal_sent
        if event["type"] == "stream_end":
            terminal_sent = True
        await callback(event)

    try:
        await session.edit_message_and_resend(message_id, new_content, emit_stream)
    except (CheckpointBranchError, RuntimeUnavailableError) as error:
        if not terminal_sent:
            await emit({"type": "error", "session_id": session_id, "terminal": False,
                        "code": error.code, "message": str(error)})
    except Exception:
        # The invocation scope emits its own ordinary terminal events.
        logger.exception("会话 %s 编辑重发失败", session_id)


async def _process_retry_turn(session_mgr, session_id: str, failure_id: str, *, principal: Principal = OPERATOR):
    """Retry one persisted, side-effect-safe failed Main turn."""
    try:
        async with _session_runtime(session_mgr, session_id, principal=principal) as runtime_session:
            session, err = await _validate_session(
                session_mgr,
                session_id,
                "重试本轮",
                session=runtime_session,
                principal=principal,
            )
            if err:
                await event_bus.emit_chat(err)
                return
            callback = _make_stream_callback(session_id, session)
            await _execute_with_events(
                session,
                session_id,
                session.retry_failed_turn(
                    failure_id=failure_id,
                    event_callback=callback,
                ),
                action_label="重试本轮",
            )
    except Exception as exc:
        from src.session_runtime.errors import RuntimeUnavailableError
        if isinstance(exc, RuntimeUnavailableError):
            await event_bus.emit_chat({
                "type": "error", "session_id": session_id, "terminal": False,
                "code": exc.code, "message": str(exc),
            })
            return
        logger.error("会话 %s 按需恢复失败: %s", session_id, exc, exc_info=True)
        await event_bus.emit_chat({
            "type": "error",
            "message": "会话恢复失败，请检查 Agent 和模型配置后重试",
            "session_id": session_id,
            "terminal": False,
        })


# ============ 对话 WebSocket ============

async def handle_chat_ws(ws: WebSocket, app_state):
    """
    处理 /ws/chat WebSocket 连接

    协议：
    - 客户端发送:
      - {"type": "message", "content": "用户消息"} — 发送到连接指定的会话
    - 服务端推送（通过 event_bus 自动广播）:
      - {"type": "token", "content": "...", "session_id": "..."} 流式 token
      - {"type": "chain_end", "messages": [...], "session_id": "..."}
      - {"type": "stream_start" / "stream_end", "session_id": "..."}
      - {"type": "error", "message": "..."}
      - {"type": "notification", "data": {...}}
    """
    await ws.accept()
    from src.agent.session_storage import watch_chat_session

    principal = web_principal(ws)
    target_session_id = ws.query_params.get("session_id")
    target_roundtable_id = ws.query_params.get("roundtable_id")
    roundtable_only = target_roundtable_id is not None or ws.query_params.get("roundtable_only") == "1"
    with watch_chat_session(None if roundtable_only else target_session_id):
        await _serve_chat_connection(
            ws, app_state, target_session_id, target_roundtable_id, roundtable_only,
            principal=principal,
        )


async def _serve_chat_connection(
    ws,
    app_state,
    target_session_id,
    target_roundtable_id,
    roundtable_only,
    *,
    principal: Principal = OPERATOR,
):
    session_mgr = app_state.session_manager
    if target_session_id:
        try:
            access_session(session_mgr, target_session_id, principal=principal, check_entry=True)
        except (PermissionError, RuntimeError):
            await _safe_send(ws, {"type": "error", "code": "session_entry_forbidden", "terminal": False})
            await ws.close(code=1008)
            return
    snapshot_error = None
    if not roundtable_only:
        try:
            await _refresh_snapshot_checkpoint(session_mgr, target_session_id, principal=principal)
        except Exception as exc:
            if getattr(exc, "code", None) != "checkpoint_unavailable":
                raise
            snapshot_error = {"type": "error", "code": "checkpoint_unavailable",
                              "message": "会话检查点存储暂不可用", "terminal": False,
                              "session_id": target_session_id}
    if roundtable_only:
        await event_bus.subscribe_roundtable(target_roundtable_id or "", ws)
    elif target_session_id:
        await event_bus.subscribe_session(target_session_id, ws)
    else:
        await event_bus.subscribe("chat_control", ws)

    # 订阅和 snapshot 入队之间没有 I/O await，确保实时事件不会越过基线快照。
    if snapshot_error is not None:
        await _safe_send(ws, snapshot_error)
    elif not roundtable_only:
        try:
            event_bus.enqueue_to_ws(
                ws,
                _resolve_session_snapshot(
                    session_mgr,
                    target_session_id,
                    bus=event_bus,
                    principal=principal,
                ),
            )
        except Exception as e:
            logger.error(f"推送会话快照失败: {e}")

    # 跟踪后台消息处理任务
    bg_tasks: set[asyncio.Task] = set()

    async def _spawn_and_track(coro):
        """创建后台任务并自动清理。"""
        task = asyncio.create_task(coro)
        bg_tasks.add(task)
        task.add_done_callback(bg_tasks.discard)
        return task

    async def _spawn_user_turn(session_id, coro, *, refuse_when_draining=True):
        """启动一次用户发起的对话轮次；运行时排空期间拒绝新轮次并提示稍后重试。"""
        try:
            release = turn_activity.admit_user_turn(refuse_when_draining=refuse_when_draining)
        except turn_activity.RuntimeDraining as error:
            coro.close()
            await _safe_send(ws, {"type": "error", "code": error.code, "message": str(error),
                                  "terminal": False, "session_id": session_id})
            return
        task = await _spawn_and_track(coro)
        task.add_done_callback(lambda _task: release())

    try:
        while True:
            raw = await ws.receive_text()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                await _safe_send(ws, {"type": "error", "message": "无效的 JSON", "terminal": False})
                continue

            if not isinstance(data, dict):
                await _safe_send(ws, {"type": "error", "message": "消息必须是 JSON 对象", "terminal": False})
                continue

            msg_type = data.get("type", "")
            if not isinstance(msg_type, str):
                await _safe_send(ws, {"type": "error", "message": "type 必须是字符串", "terminal": False})
                continue
            if roundtable_only and (msg_type in _CHAT_SESSION_COMMANDS or msg_type == "resync"):
                if msg_type in FOLLOW_UP_COMMANDS:
                    await _safe_send(ws, _follow_up_error(target_session_id, "follow_up_unavailable", data.get("client_ref")))
                    continue
                await _safe_send(ws, {
                    "type": "error",
                    "message": "圆桌连接不能执行普通会话命令",
                    "terminal": False,
                })
                continue

            if not target_session_id and msg_type in _CHAT_SESSION_COMMANDS:
                await _safe_send(ws, {"type": "error", "code": "session_required",
                                      "message": "请在连接时指定 session_id", "terminal": False})
                continue

            requested_session_id = data.get("session_id")
            if requested_session_id is not None and not isinstance(requested_session_id, str):
                await _safe_send(ws, {"type": "error", "message": "session_id 必须是字符串", "terminal": False})
                continue
            if requested_session_id and target_session_id:
                try:
                    access_session(session_mgr, requested_session_id, principal=principal, check_entry=True)
                except (PermissionError, RuntimeError):
                    await _safe_send(ws, {"type": "error", "code": "session_entry_forbidden", "terminal": False})
                    continue
            if msg_type in _BRANCH_COMMANDS:
                selected_sid = requested_session_id or target_session_id
                if not selected_sid or (target_session_id and selected_sid != target_session_id):
                    await _safe_send(ws, {"type": "error", "code": "session_entry_forbidden", "terminal": False})
                    continue
                async def branch_operation(payload=dict(data), sid=selected_sid, operation=msg_type):
                    try:
                        if operation in {"checkpoint_branches", "related_sessions"}:
                            result = await session_access.session_action_list_session_checkpoint_branches(session_mgr, sid, principal=principal)
                        elif operation == "checkpoint_history":
                            result = await session_access.session_action_session_checkpoint_history(session_mgr, sid, payload.get("branch_id"), principal=principal)
                        elif operation in {"switch_checkpoint_branch", "open_related_session"}:
                            result = await session_access.session_action_open_related_session(session_mgr, sid, payload.get("target_session_id", payload.get("branch_id")), principal=principal)
                        else:
                            result = await session_access.session_action_fork_session_checkpoint(session_mgr, sid, payload.get("message_id"), payload.get("new_content"), principal=principal, user_index=payload.get("user_index"))
                        await _safe_send(ws, {"type": "related_sessions" if operation == "related_sessions" else "checkpoint_branch", **result})
                    except Exception as error:
                        await _safe_send(ws, {"type": "error", "terminal": False,
                            "code": getattr(error, "code", "checkpoint_branch_unavailable"),
                            "message": str(error), **getattr(error, "fields", {})})
                await _spawn_and_track(branch_operation())
                continue
            if (
                target_session_id
                and requested_session_id
                and requested_session_id != target_session_id
                and (msg_type in _CHAT_SESSION_COMMANDS or msg_type == "resync")
            ):
                await _safe_send(ws, {
                    "type": "error",
                    "message": "当前连接不能访问其他会话",
                    "session_id": target_session_id,
                    "terminal": False,
                })
                continue

            if msg_type in FOLLOW_UP_COMMANDS or msg_type == "message":
                target = access_session(session_mgr, target_session_id, principal=principal, check_entry=False)
                if msg_type in FOLLOW_UP_COMMANDS or follow_ups_available(target):
                    await _spawn_and_track(_process_follow_up_command(ws, target, target_session_id, msg_type, data))
                    continue

            if msg_type in {"message", "retry_turn", "resume_checkpoint"}:
                from src.agent.session_checkpoint import checkpoint_preflight
                try:
                    preflight_session = access_session(session_mgr, target_session_id, principal=principal, check_entry=False)
                    from src.agent.checkpoint_branch_runtime import workflow_history_source
                    if msg_type != "message" or not workflow_history_source(preflight_session):
                        await checkpoint_preflight(preflight_session)
                except Exception as exc:
                    if getattr(exc, "code", None) != "checkpoint_unavailable":
                        raise
                    await _safe_send(ws, {"type": "error", "code": "checkpoint_unavailable",
                                          "message": "会话检查点存储暂不可用", "terminal": False,
                                          "session_id": requested_session_id or target_session_id})
                    continue

            if msg_type == "message":
                raw_content = data.get("content", "")
                if not isinstance(raw_content, str):
                    await _safe_send(ws, {"type": "error", "message": "content 必须是字符串", "terminal": False})
                    continue
                content = raw_content.strip()
                if not content:
                    continue
                workspace_path = None
                if getattr(preflight_session, "runtime_kind", "native") == "native":
                    workspace_path = getattr(preflight_session, "workspace_path", None)
                try:
                    attachments = _validate_message_attachments(
                        data.get("attachments"), content, workspace_path=workspace_path,
                    )
                except ValueError as exc:
                    await _safe_send(ws, {
                        "type": "error",
                        "message": str(exc),
                        "terminal": False,
                    })
                    continue

                await _spawn_user_turn(
                    target_session_id,
                    _process_session_message(
                        session_mgr,
                        target_session_id,
                        content,
                        attachments,
                        principal=principal,
                        **({"response_callback": lambda event: _safe_send(ws, event)}
                           if workflow_history_source(access_session(session_mgr, target_session_id, principal=principal, check_entry=False)) else {}),
                    ),
                )

            elif msg_type == "edit_message":
                await _safe_send(ws, {"type": "error", "session_id": target_session_id, "terminal": False,
                                      "code": "client_outdated", "message": "页面版本过旧，请刷新后再编辑"})

            elif msg_type == "rewind_and_send":
                message_id = data.get("message_id", "")
                raw_edit_content = data.get("content", "")
                if not isinstance(message_id, str) or not isinstance(raw_edit_content, str):
                    await _safe_send(ws, {"type": "error", "message": "message_id 和 content 必须是字符串", "terminal": False})
                    continue
                edit_content = raw_edit_content.strip()
                if not message_id or not edit_content:
                    await _safe_send(ws, {"type": "error", "message": "缺少 message_id 或 content", "terminal": False})
                    continue

                await _spawn_user_turn(
                    target_session_id,
                    _process_edit_message(session_mgr, target_session_id, message_id, edit_content,
                                          response_callback=lambda event: _safe_send(ws, event),
                                          principal=principal),
                )

            elif msg_type == "retry_turn":
                failure_id = data.get("failure_id", "")
                if not isinstance(failure_id, str) or not failure_id:
                    await _safe_send(ws, {
                        "type": "error",
                        "message": "缺少有效的 failure_id",
                        "terminal": False,
                    })
                    continue
                await _spawn_user_turn(
                    target_session_id,
                    _process_retry_turn(session_mgr, target_session_id, failure_id, principal=principal),
                )

            elif msg_type == "resume_checkpoint":
                # 恢复的是已存在的轮次：排空正在等它结束，只计数不拒绝。
                await _spawn_user_turn(
                    target_session_id, _process_checkpoint_resume(session_mgr, target_session_id, principal=principal),
                    refuse_when_draining=False,
                )

            elif msg_type in {"stop_checkpoint", "checkpoint_status"}:
                control_session_id = requested_session_id or target_session_id
                if control_session_id:
                    try:
                        result = await (
                            session_access.session_action_stop_checkpoint_session(session_mgr, control_session_id, principal=principal)
                            if msg_type == "stop_checkpoint"
                            else session_access.session_action_checkpoint_session_status(session_mgr, control_session_id, principal=principal)
                        )
                        await _safe_send(ws, {"type": "checkpoint_status", **result})
                    except Exception as error:
                        code = getattr(error, "code", "session_failed")
                        if code not in {"checkpoint_unavailable", "checkpoint_not_resumable", "checkpoint_stopping"}:
                            code = "session_failed"
                        await _safe_send(ws, {"type": "error", "terminal": False,
                                              "code": code,
                                              "message": "会话检查点控制失败", "session_id": control_session_id})

            elif msg_type == "ping":
                await _safe_send(ws, {"type": "pong"})

            elif msg_type == "resync":
                resync_session_id = target_session_id
                try:
                    await _refresh_snapshot_checkpoint(session_mgr, resync_session_id, principal=principal)
                except Exception as exc:
                    if getattr(exc, "code", None) != "checkpoint_unavailable":
                        raise
                    await _safe_send(ws, {"type": "error", "code": "checkpoint_unavailable",
                                          "message": "会话检查点存储暂不可用", "terminal": False,
                                          "session_id": resync_session_id})
                    continue
                event_bus.enqueue_to_ws(
                    ws,
                    _resolve_session_snapshot(
                        session_mgr,
                        resync_session_id,
                        bus=event_bus,
                        principal=principal,
                    ),
                )

            elif msg_type == "rt_start":
                rt_id = data.get("roundtable_id", "")
                if rt_id and hasattr(app_state, "roundtable_manager"):
                    result = await app_state.roundtable_manager.start(rt_id)
                    await _safe_send(ws, {"type": "rt_start_result", **result})

            elif msg_type == "rt_inject":
                rt_id = data.get("roundtable_id", "")
                inject_content = data.get("content", "").strip()
                if rt_id and inject_content and hasattr(app_state, "roundtable_manager"):
                    result = await app_state.roundtable_manager.inject(rt_id, inject_content)
                    await _safe_send(ws, {
                        "type": "rt_inject_result",
                        "success": result["success"],
                        "message": result.get("message", ""),
                    })
                else:
                    await _safe_send(ws, {"type": "error", "message": "缺少 roundtable_id 或 content"})

            elif msg_type == "rt_nominate":
                rt_id = data.get("roundtable_id", "")
                target_seat_id = data.get("target_seat_id")
                target_name = data.get("target_name")
                nominate_content = data.get("content", "")
                if rt_id and (target_seat_id or target_name) and hasattr(app_state, "roundtable_manager"):
                    result = await app_state.roundtable_manager.nominate(
                        rt_id, target_seat_id=target_seat_id, target_name=target_name, content=nominate_content,
                    )
                    await _safe_send(ws, {"type": "rt_nominate_result", **result})
                else:
                    await _safe_send(ws, {"type": "error", "message": "缺少 roundtable_id 或目标席位信息"})

            elif msg_type == "rt_pause":
                rt_id = data.get("roundtable_id", "")
                if rt_id and hasattr(app_state, "roundtable_manager"):
                    result = await app_state.roundtable_manager.pause(rt_id)
                    await _safe_send(ws, {"type": "rt_pause_result", **result})

            elif msg_type == "rt_resume":
                rt_id = data.get("roundtable_id", "")
                if rt_id and hasattr(app_state, "roundtable_manager"):
                    result = await app_state.roundtable_manager.resume(rt_id)
                    await _safe_send(ws, {"type": "rt_resume_result", **result})

            elif msg_type == "diagnose_content_safety":
                target_id = target_session_id
                request_id = str(data.get("request_id") or uuid.uuid4().hex)

                async def _diagnostic_result(success: bool, message: str):
                    await _safe_send(ws, {
                        "type": "content_safety_diagnostic_result",
                        "session_id": target_id,
                        "request_id": request_id,
                        "success": success,
                        "message": message,
                    })

                session = access_session(session_mgr, target_id, principal=principal, check_entry=False)
                if not session:
                    await _diagnostic_result(False, f"未找到会话 {target_id}")
                    continue
                if session.status == "streaming" or session.invocation_active:
                    await _diagnostic_result(False, f"会话 {target_id} 正在生成，无法同时运行诊断")
                    continue

                await _safe_send(ws, {
                    "type": "content_safety_diagnostic_accepted",
                    "session_id": target_id,
                    "request_id": request_id,
                })

                # 运行诊断（后台异步，不阻塞消息循环）
                async def _run_diagnostic(sess, sid, diagnostic_request_id):
                    try:
                        result = await sess.run_content_safety_diagnostic()
                        if result.get("success"):
                            await event_bus.emit_chat(_build_session_snapshot(sess))
                            await _safe_send(ws, {
                                "type": "content_safety_diagnostic_result",
                                "session_id": sid,
                                "request_id": diagnostic_request_id,
                                "success": True,
                                "message": result.get("message", "诊断完成"),
                            })
                        else:
                            await _safe_send(ws, {
                                "type": "content_safety_diagnostic_result",
                                "request_id": diagnostic_request_id,
                                "message": result.get("message", "诊断失败"),
                                "session_id": sid,
                                "success": False,
                            })
                    except Exception as e:
                        logger.error(f"会话 {sid} 诊断异常: {e}", exc_info=True)
                        await _safe_send(ws, {
                            "type": "content_safety_diagnostic_result",
                            "request_id": diagnostic_request_id,
                            "message": f"诊断执行异常: {e}",
                            "session_id": sid,
                            "success": False,
                        })

                await _spawn_and_track(_run_diagnostic(session, target_id, request_id))

    except WebSocketDisconnect:
        logger.info("Chat WebSocket 客户端断开")
    except Exception as e:
        logger.error(f"Chat WebSocket 错误: {e}", exc_info=True)
    finally:
        # 不取消 bg_tasks（_process_session_message 使用 event_bus 推送事件，
        # event_bus 已自动处理 WS 断线清理，取消会导致运行中 session 被错误标记为 error）
        await event_bus.unsubscribe("chat" if target_session_id or roundtable_only else "chat_control", ws)


async def _safe_send(ws: WebSocket, data: dict):
    """通过连接队列串行发送控制消息，避免和流事件并发写 WebSocket。"""
    event_bus.enqueue_to_ws(ws, data)


# ============ 事件 WebSocket ============

async def handle_events_ws(ws: WebSocket, app_state):
    """
    处理 /ws/events WebSocket 连接

    持续推送系统事件（会话状态变更、子会话通知等）
    客户端只需保持连接即可接收事件
    """
    await ws.accept()
    await event_bus.subscribe("events", ws)

    session_mgr = app_state.session_manager

    notification_task = None
    status_task = None
    try:
        notification_task = asyncio.create_task(
            _consume_notifications(ws, session_mgr)
        )

        status_task = asyncio.create_task(
            _push_status_updates(ws, app_state)
        )

        while True:
            try:
                raw = await ws.receive_text()
                data = json.loads(raw)
                if data.get("type") == "ping":
                    event_bus.enqueue_to_ws(ws, {"type": "pong"})
            except json.JSONDecodeError:
                continue

    except WebSocketDisconnect:
        logger.info("Events WebSocket 客户端断开")
    except Exception as e:
        logger.error(f"Events WebSocket 错误: {e}", exc_info=True)
    finally:
        for task in (notification_task, status_task):
            if task:
                task.cancel()
        await asyncio.gather(
            *(task for task in (notification_task, status_task) if task),
            return_exceptions=True,
        )
        await event_bus.unsubscribe("events", ws)


async def _consume_notifications(ws: WebSocket, session_mgr):
    """消费 notification_queue 并推送到 WebSocket（使用广播器）"""
    notif_queue = session_mgr.notification_broadcaster.subscribe()
    try:
        while True:
            try:
                notif = await asyncio.wait_for(
                    notif_queue.get(), timeout=1.0
                )
                event_bus.enqueue_to_ws(ws, {
                    "type": "notification",
                    "data": notif,
                })
            except asyncio.TimeoutError:
                continue
            except (asyncio.CancelledError, WebSocketDisconnect):
                break
            except Exception:
                await asyncio.sleep(1)
    finally:
        session_mgr.notification_broadcaster.unsubscribe(notif_queue)


async def _push_status_updates(ws: WebSocket, app_state):
    """定期推送系统状态到 Events WebSocket"""
    while True:
        try:
            sm = app_state.session_manager
            status = {
                "type": "status_update",
                "data": {
                    "sessions": sm.get_session_summaries(),
                    "active_sub_count": sm.get_active_sub_count(),
                    "total_sessions": sm.get_total_session_count(),
                    "main_session_id": sm.main_session_id,
                    "main_sessions": sm.get_main_session_summaries(),
                },
            }
            if not event_bus.enqueue_to_ws(ws, status):
                break
            await asyncio.sleep(2)
        except (asyncio.CancelledError, WebSocketDisconnect, asyncio.TimeoutError):
            break
        except Exception:
            await asyncio.sleep(5)
