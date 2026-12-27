"""会话查看工具与 delete_session 的调用方确认。

列表和单会话读取只投影白名单字段。删除确认不走命令审批模式，
也不改 SessionManager.delete_session 给界面和其他调用方用的原路径。
"""
from __future__ import annotations

import asyncio
from typing import Any

from src.agent.session_catalog import SessionMetadata
from src.agent.session_scope import is_interactive_main

_WAIT_MODES = {"none", "change", "terminal_or_attention"}
_RUNNING_STATUSES = {"running", "streaming"}
_MINE_RELATIONS = {"sub", "originated", "parent", "origin"}
_WAIT_FIELDS = ("wait_outcome", "elapsed_seconds", "terminal", "attention_required")


def list_sessions_for_caller(
    manager,
    caller_session_id: str,
    *,
    scope: str = "mine",
    limit: int = 20,
) -> dict:
    """列出调用方可见的会话。热会话用内存，冷会话先按文件刷新目录。"""
    invalid = _invalid_list_args(scope, limit)
    if invalid is not None:
        return invalid
    caller = _caller(manager, caller_session_id)
    if caller is None:
        return _failure("session_required", "缺少调用方会话")

    caller_id, caller_parent, caller_origin = _party_ids(caller)
    rows: list[dict] = []
    running_count = 0
    for meta in _known_metadata(manager):
        if _is_own(meta, caller_id) and _is_running(manager, meta):
            running_count += 1
        relation = _relation(meta, caller_id, caller_parent, caller_origin)
        visible = relation in _MINE_RELATIONS or (scope == "all" and not meta.parent_id)
        if scope == "mine":
            visible = relation in _MINE_RELATIONS
        if not visible:
            continue
        rows.append(_project(manager, meta, relation, detail=False))
    rows.sort(key=lambda item: (item.get("updated_at") or "", item["session_id"]), reverse=True)
    return {"success": True, "running_count": running_count, "sessions": rows[:limit]}


async def get_session_view(
    manager,
    session_id: str,
    *,
    caller_session_id: str,
    wait_for: str = "none",
    timeout_seconds: float | None = 0,
) -> dict:
    """读取一个会话。等待只对自己的会话复用现有的事件驱动等待。"""
    if wait_for not in _WAIT_MODES:
        return _failure("invalid_argument", "wait_for 只能是 none、change 或 terminal_or_attention")
    if not isinstance(session_id, str) or not session_id:
        return _failure("invalid_argument", "请指定会话 ID")
    caller = _caller(manager, caller_session_id)
    if caller is None:
        return _failure("session_required", "缺少调用方会话")

    caller_id, caller_parent, caller_origin = _party_ids(caller)
    target_id = caller_id if session_id == "self" else session_id
    meta = _metadata_for_id(manager, target_id)
    if meta is None:
        return _failure("session_not_found", f"未找到会话 {target_id}")

    own = _is_own(meta, caller_id)
    waited: dict | None = None
    if wait_for != "none":
        if not own:
            return _failure("wait_not_allowed", "只能等待自己的子代理或自己直接发起的会话")
        waited = await manager.check_sub_progress(
            session_id=target_id,
            wait_for=wait_for,
            timeout_seconds=timeout_seconds,
            caller_session_id=caller_id,
        )
        if not waited.get("success"):
            return waited
        meta = _metadata_for_id(manager, target_id) or meta

    relation = _relation(meta, caller_id, caller_parent, caller_origin)
    view = _project(manager, meta, relation, detail=True)
    view["success"] = True
    if waited is not None:
        for key in _WAIT_FIELDS:
            if key in waited:
                view[key] = waited[key]
    return view


async def delete_sessions_for_caller(
    manager,
    session_ids: list[str],
    caller_session_id: str,
) -> dict:
    """按调用方逐项删除。无人值守时只删自己和自己的会话，其余该项直接拒绝。"""
    caller = manager.sessions.get(caller_session_id) if caller_session_id else None
    if caller is None and caller_session_id:
        caller = manager.get_session(caller_session_id)
    confirm_others = is_interactive_main(caller)

    details: list[dict] = []
    for session_id in session_ids:
        result = await _delete_one(manager, session_id, caller, confirm_others=confirm_others)
        detail = {"session_id": session_id, **result}
        detail["session_id"] = session_id
        details.append(detail)
    return _batch(session_ids, details)


def _invalid_list_args(scope: str, limit: int) -> dict | None:
    if scope not in {"mine", "all"}:
        return _failure("invalid_argument", "scope 只能是 mine 或 all")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        return _failure("invalid_argument", "limit 必须是大于等于 0 的整数")
    return None


def _failure(code: str, message: str) -> dict:
    return {"success": False, "code": code, "message": message}


def _caller(manager, caller_session_id: str):
    if not isinstance(caller_session_id, str) or not caller_session_id:
        return None
    hot = manager.sessions.get(caller_session_id)
    if hot is not None:
        return hot
    return _metadata_for_id(manager, caller_session_id)


def _party_ids(party) -> tuple[str, str | None, str | None]:
    parent_id = getattr(party, "parent_id", None)
    origin_id = getattr(party, "origin_session_id", None)
    return (
        party.session_id,
        parent_id if isinstance(parent_id, str) and parent_id else None,
        origin_id if isinstance(origin_id, str) and origin_id else None,
    )


def _known_metadata(manager) -> list[SessionMetadata]:
    found: list[SessionMetadata] = []
    for session_id in sorted(set(manager.sessions) | {item.session_id for item in manager._session_catalog.values()}):
        meta = _metadata_for_id(manager, session_id)
        if meta is not None and meta.session_id == session_id:
            found.append(meta)
    return found


def _metadata_for_id(manager, session_id: str) -> SessionMetadata | None:
    # A hot session can be ahead of its file. Refreshing it here would replace
    # the newer memory state with the last saved copy.
    hot = manager.sessions.get(session_id)
    if hot is not None:
        return SessionMetadata.from_session(hot)
    from src.agent import session_lifecycle

    manager._session_catalog.refresh(session_lifecycle.SESSIONS_DIR, session_id)
    return manager._session_catalog.get(session_id)


def _relation(meta: SessionMetadata, caller_id: str, caller_parent: str | None, caller_origin: str | None) -> str | None:
    # The allowed relation values have no "self". The caller's own row omits it.
    if meta.session_id == caller_id:
        return None
    if caller_parent and meta.session_id == caller_parent:
        return "parent"
    if caller_origin and meta.session_id == caller_origin:
        return "origin"
    if meta.session_type == "sub" and meta.parent_id == caller_id:
        return "sub"
    if meta.origin_session_id == caller_id:
        return "originated"
    return "other"


def _is_own(meta: SessionMetadata, caller_id: str) -> bool:
    return (
        meta.session_type == "sub" and meta.parent_id == caller_id
    ) or meta.origin_session_id == caller_id


def _is_running(manager, meta: SessionMetadata) -> bool:
    hot = manager.sessions.get(meta.session_id)
    if hot is not None:
        if manager._is_session_executing(hot):
            return True
        return getattr(hot, "status", None) in _RUNNING_STATUSES
    return meta.status in _RUNNING_STATUSES


def _title(manager, meta: SessionMetadata) -> str:
    hot = manager.sessions.get(meta.session_id)
    if hot is not None:
        title = hot.display_title
        return title if isinstance(title, str) else ""
    return meta.task or ""


def _status(manager, meta: SessionMetadata) -> str:
    hot = manager.sessions.get(meta.session_id)
    summary = hot.get_summary() if hot is not None else meta.to_summary()
    decorated = manager._decorate_progress_summary(summary)
    status = decorated.get("status")
    return status if isinstance(status, str) and status else meta.status


def _public_error(meta: SessionMetadata) -> dict[str, str] | None:
    error = meta.last_error
    if not isinstance(error, dict):
        return None
    code = error.get("code")
    message = error.get("message")
    if isinstance(code, str) and code and isinstance(message, str) and message:
        return {"code": code, "message": message}
    return None


def _final_output(manager, session_id: str) -> tuple[str, bool]:
    from src.agent.session_lifecycle import _SUB_RESULT_MAX_CHARS

    session = manager.get_session(session_id)
    output = ""
    if session is not None:
        raw = session.get_last_assistant_message()
        output = raw if isinstance(raw, str) else ""
    return output[:_SUB_RESULT_MAX_CHARS], len(output) > _SUB_RESULT_MAX_CHARS


def _project(manager, meta: SessionMetadata, relation: str | None, *, detail: bool) -> dict:
    if detail:
        output, truncated = _final_output(manager, meta.session_id)
        loaded = manager.sessions.get(meta.session_id)
        if loaded is not None:
            meta = SessionMetadata.from_session(loaded)
    else:
        output, truncated = "", False
    row = {
        "session_id": meta.session_id,
        "title": _title(manager, meta),
        "status": _status(manager, meta),
        "agent_type": meta.agent_type,
        "runtime_kind": meta.runtime_kind or "native",
        "model": meta.model,
        "reasoning_effort": meta.reasoning_effort,
        "updated_at": meta.updated_at,
        "last_reply_preview": (meta.last_message or "")[:200],
    }
    if relation is not None:
        row["relation"] = relation
    error = _public_error(meta)
    if error is not None:
        row["last_error"] = error
    if detail:
        row["task"] = row["title"][:100]
        row["created_at"] = meta.created_at
        row["workspace_path"] = meta.workspace_path
        row["final_output"] = output
        row["final_output_truncated"] = truncated
    return row


def _batch(session_ids: list[str], details: list[dict]) -> dict:
    success_count = sum(1 for item in details if item.get("success"))
    fail_count = len(details) - success_count
    return {
        "success": fail_count == 0,
        "message": f"删除完成: {success_count} 成功, {fail_count} 失败",
        "total": len(session_ids),
        "success_count": success_count,
        "fail_count": fail_count,
        "details": details,
    }


async def _delete_one(manager, session_id: str, caller, *, confirm_others: bool) -> dict:
    session = manager.get_session(session_id)
    if session is None:
        return {"success": False, "message": f"未找到会话 {session_id}"}
    if caller is not None and session.session_id == caller.session_id:
        return await manager.delete_session(session.session_id)
    if caller is not None and _is_own_session(session, caller.session_id):
        return await _delete_target(manager, session)
    if not confirm_others:
        return _failure("permission_denied", "只有有人值守的交互主会话可以删除不是自己的会话")
    return await _delete_after_approval(manager, session, caller)


def _is_own_session(session, caller_id: str) -> bool:
    return (
        getattr(session, "session_type", None) == "sub"
        and getattr(session, "parent_id", None) == caller_id
    ) or getattr(session, "origin_session_id", None) == caller_id


async def _delete_target(manager, session) -> dict:
    # Main deletion already removes the saved tree. A sub's existing delete
    # removes only that one record, so this path removes its descendants too.
    if session.session_type == "main":
        return await manager.delete_session(session.session_id)
    deleted: list[str] = []
    for target_id in reversed(manager._session_tree_ids(session.session_id)):
        result = await manager.delete_session(target_id)
        if not result.get("success"):
            failed = dict(result)
            if deleted:
                failed.setdefault("deleted_session_ids", list(deleted))
            return failed
        deleted.extend(result.get("deleted_session_ids") or [target_id])
    return {
        "success": True,
        "message": f"会话 {session.session_id} 已删除",
        "deleted_session_ids": deleted,
        "deleted_task_ids": [],
    }


def _approval_command(manager, session) -> str:
    title = session.display_title if isinstance(session.display_title, str) else ""
    child_count = max(0, len(manager._session_tree_ids(session.session_id)) - 1)
    if child_count == 0:
        return f"「{title}」"
    return f"「{title}」和它的 {child_count} 个子会话"


async def _delete_after_approval(manager, session, caller) -> dict:
    approval = getattr(manager, "_approval_manager", None)
    if approval is None or not callable(getattr(approval, "request_approval", None)):
        # No approval manager cannot mean silent deletion. Fail this item closed.
        return _failure("approval_unavailable", "没有审批管理器，未删除该会话")
    workspace = getattr(caller, "workspace_path", None) or ""
    request = approval.request_approval(
        _approval_command(manager, session),
        caller.session_id,
        tool_name="delete_session",
        workspace=workspace,
    )
    try:
        outcome = await approval.wait_for_approval(request.request_id)
    except asyncio.CancelledError:
        reject = getattr(approval, "reject", None)
        if callable(reject):
            reject(request.request_id, "cancelled")
        raise
    if outcome == "approved":
        return await _delete_target(manager, session)
    if outcome == "timeout":
        return _failure("approval_timeout", "删除确认超时")
    return _failure("approval_rejected", "删除确认被拒绝")
