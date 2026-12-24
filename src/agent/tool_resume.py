"""Whether an unresolved external tool result blocks new user messages."""

from __future__ import annotations

from typing import Any


def blocks_new_user_message(session: Any) -> bool:
    return bool(getattr(session, "pending_tool_resolutions", None))
