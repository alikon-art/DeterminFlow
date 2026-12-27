"""留存的代理消息：一轮被中止且整轮撤回后，把发送方的输入记在会话上。

这里负责写入、持久化格式和标头，送达在 session_merge。
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any

from src.core.turn_inputs import is_turn_start_entry

REASON_ROLLED_BACK = "turn_rolled_back"
REASON_RESTART = "interrupted_by_restart"
INTERRUPTED_CODE = "interrupted_by_restart"
INTERRUPTED_MESSAGE = "上次运行中被重启打断，任务未完成"

# 会话间消息标头里的类型名。task 只出现在留存送达里：子代理当初领到的任务。
ROUTE_KIND_LABELS = {
    "report": "完成回报",
    "turn_end": "本轮结束",
    "failure": "失败",
    "stopped": "被中止",
    "message": "消息",
    "awaiting_input": "等待用户回答",
}
_KIND_LABELS = {**ROUTE_KIND_LABELS, "task": "原始任务"}
_KINDS = frozenset(_KIND_LABELS)
_REASONS = frozenset({REASON_ROLLED_BACK, REASON_RESTART})
_SOURCE_KEYS = ("session_id", "relation", "title", "kind")
_HEADER_START = "[来自"
_HEADER_END = " · 非用户输入]\n\n"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_held_messages(raw: object) -> list[dict]:
    """读取会话文件里的留存消息，丢掉格式不对的条目。"""
    if not isinstance(raw, list):
        return []
    parsed: list[dict] = []
    for item in raw:
        if not isinstance(item, dict) or not isinstance(item.get("content"), str):
            continue
        if item.get("kind") not in _KINDS or item.get("reason") not in _REASONS:
            continue
        seq = item.get("seq")
        created_at = item.get("created_at")
        parsed.append(held_entry(
            item["content"],
            agent_source=item.get("agent_source"),
            kind=item["kind"],
            reason=item["reason"],
            seq=seq if isinstance(seq, int) and not isinstance(seq, bool) else None,
            created_at=created_at if isinstance(created_at, str) and created_at else None,
            record_id=item.get("record_id"),
        ))
    return parsed


def held_entry(
    content: str,
    *,
    agent_source: Any,
    kind: str,
    reason: str,
    seq: int | None = None,
    created_at: str | None = None,
    record_id: Any = None,
) -> dict:
    """record_id 只在原输入条目还标着“未被接收”留在 record 里时才有，送达前据此去掉那一条。"""
    source = None
    if isinstance(agent_source, dict):
        source = {key: agent_source.get(key) for key in _SOURCE_KEYS}
    return {
        "content": content,
        "agent_source": source,
        "kind": kind,
        "seq": seq,
        "created_at": created_at or _now(),
        "reason": reason,
        **({"record_id": record_id} if isinstance(record_id, str) and record_id else {}),
    }


def agent_header(agent_source: Any, kind: str) -> str:
    """会话间消息给模型看的标头行。"""
    if not isinstance(agent_source, dict):
        return f"[来自其他会话的{_KIND_LABELS[kind]} · 非用户输入]"
    return (
        f"[来自{agent_source.get('relation')}「{agent_source.get('title') or ''}」"
        f"({agent_source.get('session_id')}) 的{_KIND_LABELS[kind]} · 非用户输入]"
    )


def strip_agent_header(content: str) -> str:
    """去掉 route_message 加在正文前的标头。"""
    if content.startswith(_HEADER_START):
        _, separator, body = content.partition(_HEADER_END)
        if separator:
            return body
    return content


def _is_agent_source(source: Any) -> bool:
    return isinstance(source, str) and source.startswith("agent:")


def _kind_of(agent_source: Any) -> str:
    kind = agent_source.get("kind") if isinstance(agent_source, dict) else None
    return kind if kind in _KINDS else "message"


def agent_turn_input(msg: Any) -> dict | None:
    """消费者拿到锁后记下这一轮的代理输入。用户输入返回 None。"""
    if not _is_agent_source(msg.source):
        return None
    return {
        "source": msg.source,
        "content": strip_agent_header(msg.content),
        "agent_source": deepcopy(msg.agent_source),
        "kind": _kind_of(msg.agent_source),
        "created_at": datetime.fromtimestamp(msg.timestamp, timezone.utc).isoformat(),
    }


def first_task_input(session: Any, content: str, parent: Any, parent_title: str) -> dict:
    """子代理首轮任务的显式标记。它的 source 与用户输入相同，不能靠 source 识别。"""
    return {
        "source": f"agent:{session.parent_id}",
        "content": content,
        "agent_source": {
            "session_id": session.parent_id,
            "relation": "父会话",
            "title": parent_title if parent is not None else "",
            "kind": "task",
        },
        "kind": "task",
        "created_at": _now(),
    }


def manager_shutting_down(session: Any) -> bool:
    manager = getattr(session, "_checkpoint_manager", None)
    return getattr(manager, "_runtime_shutting_down", False) is True


def mark_turn_rolled_back(session: Any, popped: dict | None = None) -> None:
    """本轮整轮撤回：记下结果，并留存来自代理的输入。同一轮只留一条。

    popped 是刚从 record 弹出的输入条目，恢复执行的轮次没有内存标记时用它判断来源。
    """
    outcome = session._turn_outcome
    already_held = outcome.get("held", False)
    outcome["rolled_back"] = True
    if already_held:
        return
    shutting_down = manager_shutting_down(session)
    if session.termination_requested and not shutting_down:
        return  # 会话正在被终止或删除，不会再有下一轮。
    turn_input = session._turn_agent_input
    if turn_input is None and session._first_task_input is not None:
        if popped is None or popped.get("content") == session._first_task_input["content"]:
            turn_input = session._first_task_input
    if turn_input is None and isinstance(popped, dict) and _is_agent_source(popped.get("source")):
        turn_input = {
            "content": strip_agent_header(str(popped.get("content") or "")),
            "agent_source": popped.get("agent_source"),
            "kind": _kind_of(popped.get("agent_source")),
            "created_at": popped.get("created_at"),
        }
    if turn_input is None:
        return
    outcome["held"] = True
    record_id = _clear_leftover_input(session) if popped is None else None
    session.held_messages.append(held_entry(
        turn_input["content"],
        agent_source=turn_input["agent_source"],
        kind=turn_input["kind"],
        created_at=turn_input["created_at"],
        reason=REASON_RESTART if shutting_down and not session._abort_requested else REASON_ROLLED_BACK,
        record_id=record_id,
    ))


def _clear_leftover_input(session: Any) -> str | None:
    """输入没能从 record 末尾弹掉时处理本轮的原条目，避免重新送达后出现两份。

    压缩之后被停：条目后面只跟着分隔条，直接去掉。
    没交给模型：条目留着给界面显示“未被接收”，返回它的 ID，送达前再去掉。
    """
    baseline = {entry.get("id") for entry in (session._invocation_checkpoint or {}).get("record", ())}
    index = next((position for position in range(len(session.record) - 1, -1, -1)
                  if is_turn_start_entry(session.record[position])), None)
    if index is None or session.record[index].get("id") in baseline:
        return None
    entry = session.record[index]
    if (entry.get("input_receipt") or {}).get("state") == "not_received":
        return entry.get("id")
    if session._abort_requested and not any(
        item.get("type") in {"user", "assistant", "tool"} for item in session.record[index + 1:]
    ):
        session.record = [*session.record[:index], *session.record[index + 1:]]
    return None


def drop_redelivered_originals(session: Any) -> None:
    """新一轮开始前，去掉留存消息留在 record 里的“未被接收”原条目。"""
    originals = {item["record_id"]: item["content"] for item in session.held_messages if "record_id" in item}
    if not originals:
        return
    session.record = [
        entry for entry in session.record
        if not (
            entry.get("id") in originals and is_turn_start_entry(entry)
            and (entry.get("input_receipt") or {}).get("state") == "not_received"
            and strip_agent_header(str(entry.get("content") or "")) == originals[entry["id"]]
        )
    ]
    session.held_messages = [
        {key: value for key, value in item.items() if key != "record_id"} for item in session.held_messages
    ]


def is_restart_tracked_sub(session: Any) -> bool:
    """原生或 CLI 的交互子代理。工作流、定时任务和插件后台会话不算。"""
    from src.agent.session_scope import is_interactive_delegated_sub

    return bool(
        getattr(session, "parent_id", None)
        and not getattr(session, "workflow_id", None)
        and getattr(session, "lifecycle_profile", "task") == "task"
        and is_interactive_delegated_sub(session)
    )


def interrupted_error() -> dict[str, str]:
    return {"code": INTERRUPTED_CODE, "message": INTERRUPTED_MESSAGE, "occurred_at": _now()}


def note_shutdown_interrupt(session: Any) -> None:
    """进程退出时正在跑的一轮。用户中止、stop_session 和终止都不算。"""
    if (
        not manager_shutting_down(session)
        or session._abort_requested
        or session.termination_requested
    ):
        return
    origin_id = session.origin_session_id
    turn_input = session._turn_agent_input
    handling_origin = bool(
        session.session_type == "main" and origin_id
        and turn_input is not None and turn_input["source"] == f"agent:{origin_id}"
    )
    if not (handling_origin or is_restart_tracked_sub(session)):
        return
    session.last_error = interrupted_error()
    session._interrupted_by_shutdown = True


def shutdown_status(session: Any) -> str:
    """关停落盘的状态。被打断的轮次保留 streaming，下次启动的扫描据此识别。"""
    if session._interrupted_by_shutdown:
        return "streaming"
    if session.status not in {"running", "streaming"}:
        return session.status
    if not session.termination_requested and is_restart_tracked_sub(session):
        return "streaming"
    return "error"
