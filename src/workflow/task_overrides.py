"""Validation error for Task creation options."""

from __future__ import annotations

from typing import Any


# Older Task snapshots may still carry this node parameter. It has no effect.
MODEL_PARAMS_OVERRIDE_KEY = "_model_params_override"


class TaskOverrideValidationError(ValueError):
    """A stable validation failure suitable for extension and HTTP callers."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code

    def to_result(self) -> dict[str, Any]:
        return {
            "success": False,
            "error": self.code,
            "message": str(self),
        }
