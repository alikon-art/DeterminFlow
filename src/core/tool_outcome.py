"""Classify operation envelopes without confusing a failed task with a failed query."""
from __future__ import annotations

from src.core.tool_envelope import result_outcome


def tool_result_status(output) -> str:
    status = str(getattr(output, "status", "") or "").lower()
    fallback = ("failed" if status in {"error", "failed", "failure"} else
                "cancelled" if status in {"cancelled", "canceled", "aborted"} else "completed")
    return result_outcome(getattr(output, "content", output)) or fallback
