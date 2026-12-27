"""会话间长结果：统一 4,000 字上限，调用方只传不带标头的正文。

子代理上报的产出路径也在这里按工作目录解析；工具层不直接访问宿主文件系统。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

HANDOFF_MAX_CHARS = 4000


def recipient_is_sub_session(manager: Any, to_session_id: str) -> bool:
    """接收方是子会话时，截断后缀不能指向它没有的查看工具。"""
    sessions = getattr(manager, "sessions", None)
    target = sessions.get(to_session_id) if isinstance(sessions, dict) else None
    if target is None:
        catalog = getattr(manager, "_session_catalog", None)
        getter = getattr(catalog, "get", None)
        if callable(getter):
            try:
                target = getter(to_session_id)
            except Exception:
                target = None
    return getattr(target, "session_type", None) == "sub"


def clip_handoff_text(text: str, *, session_id: str, recipient_is_sub: bool) -> str:
    """超过 4,000 字时保留前 4,000 字，并在末尾加上全文长度。

    接收方是子会话时只写截断和字数。其他接收方同时写明用哪个查看工具读全文。
    """
    if len(text) <= HANDOFF_MAX_CHARS:
        return text
    full_count = len(text)
    head = text[:HANDOFF_MAX_CHARS]
    if recipient_is_sub:
        # 方案写的短句没有括号。这里加上与长句相同的全角括号，避免贴在正文最后一个字上。
        return f"{head}（已截断：全文 {full_count} 字）"
    return (
        f"{head}（已截断：全文 {full_count} 字，用 get_session(session_id=\"{session_id}\") 读取；"
        "超过 2 万字的部分用 get_session_messages）"
    )


def artifact_note(session: Any, artifact_path: str) -> str:
    """按子代理工作目录解析绝对路径。文件不存在时照常说明，不拒绝转交。"""
    raw = (artifact_path or "").strip()
    if not raw:
        return ""
    path = Path(raw).expanduser()
    workspace = getattr(session, "workspace_path", None) if session is not None else None
    if not path.is_absolute() and workspace:
        path = Path(workspace) / path
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError, ValueError):
        resolved = path
    try:
        exists = resolved.is_file()
    except OSError:
        exists = False
    missing = "" if exists else "（文件不存在）"
    return f"\n完整产出: {resolved}{missing}"


async def deliver_handoff(
    manager: Any,
    session: Any,
    to_session_id: str,
    content: str,
    *,
    kind: str,
) -> None:
    """把截断后的正文交给 route_message。标头由 route_message 生成。"""
    if manager is None or not to_session_id:
        return
    body = clip_handoff_text(
        content,
        session_id=getattr(session, "session_id", ""),
        recipient_is_sub=recipient_is_sub_session(manager, to_session_id),
    )
    try:
        await manager.route_message(
            from_session_id=session.session_id,
            to_session_id=to_session_id,
            content=body,
            kind=kind,
        )
    except Exception:
        logger.warning("会话 %s 的结果转交失败", getattr(session, "session_id", ""), exc_info=True)
