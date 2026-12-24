"""Model metadata kept when assistant messages are replayed."""
from __future__ import annotations

from typing import Any


def assistant_replay_metadata(fields: dict[str, Any]) -> dict[str, Any]:
    return {key: fields[key] for key in ("reasoning_content",) if fields.get(key)}
