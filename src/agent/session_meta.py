"""A conversation's own title and its pin, as the session list shows them."""
from __future__ import annotations

from typing import Any

from src.agent.session_pins import PinsUnreadable, SessionPinStore, session_pin_store

TITLE_MAX = 100
UNCHANGED: Any = object()


class SessionMetaError(RuntimeError):
    def __init__(self, code: str, message: str, *, status_code: int = 409):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class SessionMetaMixin:
    sessions: dict[str, Any]
    _session_catalog: Any

    def session_pins(self) -> SessionPinStore:
        """Pins live beside the sessions directory, in the data directory."""
        from src.agent import session_lifecycle

        return session_pin_store(session_lifecycle.SESSIONS_DIR.parent)

    def with_pins(self, summaries: list[dict]) -> list[dict]:
        pins = self.session_pins().visible_pins()
        for summary in summaries:
            summary["pinned_at"] = pins.get(summary["session_id"])
        return summaries

    async def update_session_meta(self, session_id: str, *, title: Any = UNCHANGED,
                                  pinned: bool | None = None) -> dict[str, Any]:
        """Rename or pin a saved conversation; renaming does not count as activity."""
        from src.agent import session_lifecycle
        from src.agent.session_lifecycle import _try_emit_event
        from src.storage_retention.units import is_chat_root

        session = self.get_session(session_id)
        if session is None or not (session_lifecycle.SESSIONS_DIR / f"{session_id}.json").exists():
            raise LookupError(f"未找到会话 {session_id}")
        if not is_chat_root(session):
            raise SessionMetaError("not_chat_root", "只有对话会话可以重命名或置顶")
        cleaned = UNCHANGED if title is UNCHANGED else (title or "").strip() or None
        if cleaned not in (UNCHANGED, None) and len(cleaned) > TITLE_MAX:
            raise SessionMetaError("title_too_long", f"标题最多 {TITLE_MAX} 字", status_code=400)
        pins = self.session_pins()
        if pinned is not None:
            try:
                pins.set_pinned(session_id, pinned)
            except PinsUnreadable as error:
                raise SessionMetaError(error.code, "置顶记录无法读取，暂不能修改置顶") from error
        if cleaned is not UNCHANGED and cleaned != session.custom_title:
            previous, session.custom_title = session.custom_title, cleaned
            try:
                await session.async_save(force=True, strict=True)
            except BaseException:
                session.custom_title = previous
                raise
            self._session_catalog.upsert_session(session)
        self._signal_session_update(session_id)
        _try_emit_event({"type": "session_update", "action": "updated", "session_id": session_id})
        return {
            "session_id": session_id,
            "task": session.display_title[:TITLE_MAX],
            "custom_title": session.custom_title,
            "pinned_at": pins.visible_pins().get(session_id),
        }
