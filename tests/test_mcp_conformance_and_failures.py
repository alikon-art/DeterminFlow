"""Tests for tool_failure_code ExceptionGroup traversal."""

from __future__ import annotations

from src.core.tool_failures import (
    ToolAuthorizationFailed,
    ToolRequestTimeout,
    ToolResolutionConflict,
    tool_failure_code,
)


def test_tool_failure_code_traverses_exception_groups():
    assert tool_failure_code(ToolAuthorizationFailed("401")) == "tool_authorization_failed"
    assert tool_failure_code(ToolRequestTimeout("to")) == "tool_request_timeout"
    assert tool_failure_code(ToolResolutionConflict("c")) == "tool_resolution_conflict"
    assert tool_failure_code(ValueError("plain")) is None

    single_group = ExceptionGroup(
        "outer",
        [ValueError("noise"), ToolAuthorizationFailed("401"), ToolRequestTimeout("to")],
    )
    assert tool_failure_code(single_group) == "tool_authorization_failed"

    wrapped_leaf = RuntimeError("wrapper")
    wrapped_leaf.__cause__ = ToolRequestTimeout("deep timeout")
    nested_group = ExceptionGroup(
        "outer",
        [
            KeyError("other"),
            ExceptionGroup("inner", [ValueError("nope"), wrapped_leaf]),
        ],
    )
    assert tool_failure_code(nested_group) == "tool_request_timeout"

    base_group = BaseExceptionGroup(
        "base",
        [KeyboardInterrupt(), ExceptionGroup("sub", [ToolResolutionConflict("mismatch")])],
    )
    assert tool_failure_code(base_group) == "tool_resolution_conflict"

    unmatched_group = ExceptionGroup("outer", [ValueError("a"), RuntimeError("b")])
    assert tool_failure_code(unmatched_group) is None

    wrapped_group = RuntimeError("top")
    wrapped_group.__cause__ = ExceptionGroup("eg", [ToolRequestTimeout("inner")])
    assert tool_failure_code(wrapped_group) == "tool_request_timeout"
