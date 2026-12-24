"""System injections for user turns.

The persisted message content remains the display-authoritative user text.  The
injections are stored separately and composed only when a HumanMessage is built
for inference.
"""

from __future__ import annotations

from typing import Any


def compose_user_model_content(
    content: str,
    *,
    injection_meta: list[dict[str, Any]] | None = None,
) -> str:
    """Compose model input without changing the display-authoritative content."""
    injections = [
        str(item.get("content", ""))
        for item in (injection_meta or [])
        if str(item.get("content", ""))
    ]
    if not injections:
        return content

    sections: list[str] = []
    sections.append(
        "<SYSTEM_INJECTION>\n"
        + "\n".join(injections)
        + "\n</SYSTEM_INJECTION>"
    )
    sections.append(f"<USER_MESSAGE>\n{content}\n</USER_MESSAGE>")
    return "\n".join(sections)
