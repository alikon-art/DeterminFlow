"""Recognize the two reserved Task sidecar names, never arbitrary JSON files."""
from __future__ import annotations

import re


_TASK_SIDECAR_NAME = re.compile(
    r"[A-Za-z0-9_-]+\.(?:memory-grant|meter)\.json"
)


def is_task_sidecar_name(name: str) -> bool:
    """These files carry callback grants or metering, not Task state/status.

    Callers must still reject unsafe filesystem entries before skipping them.
    All other JSON filenames remain subject to their normal Task validation.
    """
    return _TASK_SIDECAR_NAME.fullmatch(name) is not None
