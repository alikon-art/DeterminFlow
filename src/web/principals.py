"""Map web connections to caller principals."""
from __future__ import annotations

from src.core.principal import OPERATOR, Principal


def web_principal(connection) -> Principal:
    """The one place a web request or WebSocket is mapped to a principal."""
    return OPERATOR
