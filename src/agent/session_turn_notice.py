"""本轮的来源、回报对象和收尾转交。异常结束只通知一次，标记放在会话对象上，异常出口也能读到。"""
from __future__ import annotations

import logging
from typing import Any

from src.core.turn_inputs import is_steer_entry, is_turn_start_entry

logger = logging.getLogger(__name__)

PARENT_ALIAS = "parent"
# 与 route_message 写进 agent_source 的关系词一致。
_SIBLING_RELATION = "同级子代理"

_RESUMABLE_ENDING = "会话已保留，可用 send_message 续接或另派"
_CLI_ERROR_ENDING = "可另派"
_EMPTY_OUTPUT_REASON = "本轮结束但没有输出"
_STOPPED_REASON = "本轮被用户中止"

REASON_EXECUTION_LIMIT = "当前对话已达递归上限"
REASON_CONTENT_SAFETY = "请求被安全审查拦截"
REASON_CONTENT_FILTER = "生成内容被安全审查拦截"


def reset_turn_notice_state(session: Any) -> None:
    """新的一轮开始时清掉上一轮的回报、通知和工具停止标记。"""
    session._turn_notice_sent = False
    session._turn_reported_parent = False
    session._turn_reported_origin = False
    session._turn_reported_targets = set()
    session._turn_source = "human"
    session._turn_stopped_by_tool = False


def begin_turn_sources(session: Any, agent_source: dict | None, *, resumed: bool = False) -> None:
    """每轮开始时重置并记下送达本轮的会话间消息来源。

    不放进 reset_turn_notice_state：CLI 宿主在来源记下之后还会再调用它一次。
    恢复执行的轮次没有新输入，来源取这一轮原来的输入条目和已并入的消息。
    回合中并入的消息在送达时追加进来。
    """
    sources = [agent_source]
    if resumed:
        start = next((index for index in range(len(session.record) - 1, -1, -1)
                      if is_turn_start_entry(session.record[index])), None)
        sources = [] if start is None else [
            {**entry["agent_source"], "merged": True} if is_steer_entry(entry) else entry["agent_source"]
            for entry in session.record[start:] if isinstance(entry.get("agent_source"), dict)
        ]
    elif agent_source is None and session._first_task_input is not None:
        # 首轮任务的 source 与用户输入相同，按显式标记认作父会话的消息。
        sources = [session._first_task_input["agent_source"]]
    session._turn_agent_sources = [dict(item) for item in sources if isinstance(item, dict)]


def resolve_message_target(target_id: Any, parent_id: str | None) -> str | None:
    """send_message 的 session_id 填 parent 时换成真实的父会话 ID；没有父会话时返回 None。"""
    if not isinstance(target_id, str):
        return None
    if target_id.strip() == PARENT_ALIAS:
        return parent_id or None
    return target_id


def note_native_report(
    session: Any,
    tool_name: str,
    target_id: str | None,
    reported_to_parent: bool,
    reported_to_origin: bool,
) -> tuple[bool, bool]:
    """complete_task 或发往父会话、发起方的 send_message 记到会话上。"""
    if tool_name == "complete_task":
        reported_to_parent = True
    elif tool_name == "send_message":
        parent_id = getattr(session, "parent_id", None)
        origin_id = getattr(session, "origin_session_id", None)
        if parent_id and (not target_id or target_id == parent_id):
            reported_to_parent = True
        if origin_id and target_id == origin_id:
            reported_to_origin = True
        if target_id:
            session._turn_reported_targets.add(target_id)
    if reported_to_parent:
        session._turn_reported_parent = True
    if reported_to_origin:
        session._turn_reported_origin = True
    return reported_to_parent, reported_to_origin


def _message_senders(session: Any, *, merged_only: bool = False) -> set:
    """本轮送达过消息或任务的会话。通知类（本轮结束、失败等）不算。"""
    return {
        item.get("session_id") for item in getattr(session, "_turn_agent_sources", None) or []
        if item.get("kind", "message") in {"message", "task"} and (item.get("merged") or not merged_only)
    }


def notice_target(session: Any, source: str | None) -> tuple[str, str] | None:
    """交互子会话通知父会话。被发起会话只在本轮处理了发起方消息（包括并入的）时通知发起方。"""
    turn_source = source if source is not None else getattr(session, "_turn_source", "human")
    if (
        getattr(session, "session_type", None) == "sub"
        and getattr(session, "parent_id", None)
        and getattr(session, "runtime_scope", None) == "interactive"
        and not getattr(session, "workflow_id", None)
        and getattr(session, "_on_node_complete", None) is None
    ):
        return session.parent_id, "parent"
    origin_id = getattr(session, "origin_session_id", None)
    if (
        getattr(session, "session_type", None) == "main"
        and origin_id
        and (turn_source == f"agent:{origin_id}" or origin_id in _message_senders(session, merged_only=True))
    ):
        return origin_id, "origin"
    return None


def turn_reported_to(session: Any, target_id: str) -> bool:
    """本轮是否已经向这个会话回报过。原生会话和 CLI 工具桥的记录都算。"""
    if (
        target_id in (getattr(session, "_turn_reported_targets", None) or ())
        or target_id in (getattr(session, "delegate_bridge_send_targets", None) or ())
    ):
        return True
    if target_id == getattr(session, "parent_id", None):
        return bool(
            getattr(session, "_turn_reported_parent", False)
            or "complete_task" in (getattr(session, "delegate_bridge_calls", None) or ())
        )
    if target_id == getattr(session, "origin_session_id", None):
        return bool(getattr(session, "_turn_reported_origin", False))
    return False


def handoff_targets(session: Any, source: str | None) -> list[str]:
    """本轮结束的兜底转交发给谁。

    子会话：本轮有同级子代理发来的 message 时发给这些发送方，父会话同一轮也发来过 message 时一并发给它；
    没有同级的 message 时发给父会话。
    被发起会话：本轮处理了发起方的消息时发给发起方。
    已经回报过的不再发。只送来通知（本轮结束、失败等）的会话也不发，避免两个会话互相触发。
    """
    target = notice_target(session, source)
    if target is None:
        return []
    default_id, audience = target
    sources = getattr(session, "_turn_agent_sources", None) or []
    message_senders = _message_senders(session)
    notice_senders = {item.get("session_id") for item in sources} - message_senders
    siblings: list[str] = []
    if audience == "parent":
        siblings = list(dict.fromkeys(
            item["session_id"] for item in sources
            if item.get("relation") == _SIBLING_RELATION and item.get("session_id") in message_senders
            and item.get("session_id")
        ))
    targets = [default_id] if not siblings or default_id in message_senders else []
    return [
        target_id for target_id in [*targets, *siblings]
        if target_id not in notice_senders and not turn_reported_to(session, target_id)
    ]


async def route_turn_handoff(manager: Any, session: Any, final_text: str, *, source: str) -> None:
    """本轮结束的兜底转交，原生和 CLI 会话共用。正文不带标头，上限 4,000 字。"""
    from src.agent.session_handoff import deliver_handoff

    deferred_question = getattr(session, "_turn_deferred_input_question", None)
    wrap_up_recap = getattr(session, "_turn_wrap_up_recap", None)
    if not final_text.strip() and not deferred_question and not wrap_up_recap:
        await notify_empty_output(session, source=source, manager=manager)
        return
    if manager is None:
        return
    body, kind = final_text, "turn_end"
    if getattr(session, "session_type", None) == "main":
        if deferred_question:
            body, kind = deferred_question, "awaiting_input"
        elif wrap_up_recap:
            tail = final_text.strip()
            body = f"{wrap_up_recap} {tail}" if tail else wrap_up_recap
    if not body.strip():
        return
    for target_id in handoff_targets(session, source):
        await deliver_handoff(manager, session, target_id, body, kind=kind)


def notice_ending(session: Any, *, execution_failed: bool = False) -> str:
    """非原生子会话执行失败后，通知结尾写「可另派」。

    execution_failed 表示这一轮是异常退出。结尾不读取当时的 status。
    消费循环调用本函数时，status 可能还是 streaming。
    宿主抛错后，_locked_invocation_scope 会把子会话写成 error。
    之后 check_delegate_delivery 拒绝再投递。
    status 已经是 error 的非原生子会话也不能续接。
    空回复和界面中止不传 execution_failed。
    """
    cli_sub = (
        getattr(session, "runtime_kind", "native") != "native"
        and getattr(session, "session_type", None) == "sub"
    )
    if cli_sub and (execution_failed or getattr(session, "status", None) == "error"):
        return _CLI_ERROR_ENDING
    return _RESUMABLE_ENDING


def compose_turn_notice(kind: str, reason: str, code: str | None, ending: str) -> str:
    if kind == "stopped":
        return f"{_STOPPED_REASON}。{ending}"
    if reason == _EMPTY_OUTPUT_REASON:
        return f"{_EMPTY_OUTPUT_REASON}。{ending}"
    if code:
        return f"本轮失败：{reason}（错误码 {code}）。{ending}"
    return f"本轮失败：{reason}。{ending}"


def failure_reason_and_code(
    session: Any,
    error: BaseException,
    *,
    reason: str | None = None,
    code: str | None = None,
) -> tuple[str, str | None]:
    """优先用已经记在会话上的公开原因，避免把厂商内部正文发给对方。"""
    if reason is not None:
        return reason, code
    last_error = getattr(session, "last_error", None)
    if isinstance(last_error, dict):
        message = last_error.get("message")
        if isinstance(message, str) and message.strip():
            last_code = last_error.get("code")
            return message.strip(), (str(last_code) if last_code else code)
    if getattr(session, "runtime_kind", "native") != "native":
        from src.core.provider_errors import present_session_error

        presented = present_session_error(error)
        return presented.message, presented.code
    error_code = getattr(error, "code", None)
    return str(error), (str(error_code) if error_code else None)


async def send_turn_notice(
    session: Any,
    *,
    kind: str,
    reason: str,
    code: str | None = None,
    source: str | None = None,
    manager: Any = None,
    execution_failed: bool = False,
) -> bool:
    """向父会话或发起方发一条异常结束消息。同一轮只发一次。返回这次是否真的送出。"""
    if getattr(session, "_turn_notice_sent", False):
        return False
    if kind == "stopped" and getattr(session, "_turn_stopped_by_tool", False):
        return False
    target = notice_target(session, source)
    if target is None:
        return False
    to_session_id, _audience = target
    if turn_reported_to(session, to_session_id):
        return False
    route_manager = manager if manager is not None else getattr(session, "_checkpoint_manager", None)
    if route_manager is None:
        logger.warning("会话 %s 没有管理器，异常结束通知未发送", getattr(session, "session_id", ""))
        return False
    body = compose_turn_notice(
        kind, reason, code, notice_ending(session, execution_failed=execution_failed),
    )
    session._turn_notice_sent = True
    try:
        result = await route_manager.route_message(
            from_session_id=session.session_id,
            to_session_id=to_session_id,
            content=body,
            kind=kind,
        )
    except Exception:
        logger.warning("会话 %s 的异常结束通知发送失败", session.session_id, exc_info=True)
        return False
    return isinstance(result, dict) and result.get("success") is True


async def notify_turn_failure(
    session: Any,
    error: BaseException,
    *,
    source: str | None = None,
    reason: str | None = None,
    code: str | None = None,
    manager: Any = None,
) -> bool:
    """发一条失败通知，返回是否真的送出。"""
    public_reason, public_code = failure_reason_and_code(session, error, reason=reason, code=code)
    return await send_turn_notice(
        session,
        kind="failure",
        reason=public_reason,
        code=public_code,
        source=source,
        manager=manager,
        execution_failed=True,
    )


async def notify_turn_stopped(
    session: Any,
    *,
    source: str | None = None,
    manager: Any = None,
) -> None:
    await send_turn_notice(
        session,
        kind="stopped",
        reason=_STOPPED_REASON,
        source=source,
        manager=manager,
    )


async def notify_empty_output(
    session: Any,
    *,
    source: str | None = None,
    manager: Any = None,
) -> None:
    await send_turn_notice(
        session,
        kind="failure",
        reason=_EMPTY_OUTPUT_REASON,
        source=source,
        manager=manager,
    )
