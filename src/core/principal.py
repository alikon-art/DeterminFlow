"""Caller principal definitions for entry-layer session access."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Principal:
    kind: Literal["operator", "session_token", "plugin", "system"]
    owner: str = ""  # plugin id when kind == "plugin"
    scope_hash: str = ""
    external_ref: str = ""
    session_id: str | None = None  # the one session a session token is bound to


OPERATOR = Principal(kind="operator")


def session_token_principal(session_id: str) -> Principal:
    return Principal(kind="session_token", session_id=session_id)
