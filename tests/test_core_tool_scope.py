"""Trusted v1 session metadata controls tool schemas and dispatch."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.core.tool_guard import make_guarded_wrapper
from src.core.tool_scope import available_session_tools, tool_matches_session
from src.session.context import _session_ctx


SCOPE = {"resource_owner": "fixture-product", "lifecycle_profile": "historical_conversation", "agent_type": "main"}


@pytest.mark.parametrize("scope", [None, {}, {"unknown": "yes"}, {"resource_owner": ""}, [], "fixture-product"])
def test_invalid_scope_fails_closed(scope):
    assert not tool_matches_session(SimpleNamespace(metadata={"session_scope": scope}), SCOPE)


def test_filter_matches_trusted_context_and_preserves_unrestricted_tools():
    scoped = SimpleNamespace(metadata={"session_scope": SCOPE})
    unrestricted = SimpleNamespace(metadata=None)
    assert available_session_tools([scoped, unrestricted], SCOPE) == [scoped, unrestricted]
    for key in SCOPE:
        assert available_session_tools([scoped, unrestricted], {**SCOPE, key: "wrong"}) == [unrestricted]


@pytest.mark.parametrize("authorized", [False, True])
def test_v1_guard_checks_scope_before_tool_execution(authorized):
    async def scenario():
        execute = AsyncMock(return_value="result")
        request = SimpleNamespace(
            state={"remaining_rounds": 2}, tool_call={"id": "call", "name": "product"},
            tool=SimpleNamespace(metadata={"session_scope": SCOPE}),
        )
        token = _session_ctx.set(SCOPE if authorized else {})
        try:
            result = await make_guarded_wrapper()(request, execute)
            if authorized:
                assert result == "result"
                execute.assert_awaited_once_with(request)
            else:
                assert result.status == "error"
                assert result.tool_call_id == "call"
                execute.assert_not_called()
        finally:
            _session_ctx.reset(token)

    asyncio.run(scenario())


# --- Merged from test_core_tool_results.py ---
"""Legacy Core result semantics must not grant plugin or file-content authority."""
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import ToolMessage

from src.core.tool_results import normalize_core_tool_result
from src.mcp.tool_adapter import create_session_tools
from src.tools.coding_tools import _read_file, create_coding_tools_direct


@pytest.mark.parametrize("body", [{"error": "missing file"}, {"success": False}, {"ok": False}])
def test_known_core_envelopes_keep_content_and_report_error(body):
    tool = SimpleNamespace(name="read_file", coroutine=_read_file)
    message = ToolMessage(content=json.dumps(body), tool_call_id="call")
    result = normalize_core_tool_result(tool, message)
    assert result.status == "error" and result.content == message.content


@pytest.mark.parametrize("body", [
    {"content": '{"error":"text from a user file"}'},
    {"success": True, "error": None}, {"rows": [{"success": False}]}, "plain file contents",
])
def test_nested_data_is_not_an_error_envelope(body):
    tool = SimpleNamespace(name="read_file", coroutine=_read_file)
    message = ToolMessage(content=json.dumps(body), tool_call_id="call")
    assert normalize_core_tool_result(tool, message) is message


def test_envelope_failure_is_a_native_error_for_any_tool():
    tool = SimpleNamespace(name="workspace_read", coroutine=None)
    body = {"ok": False, "error": {"code": "not_found", "reason": "workspace_not_found",
                                   "message": "文件不存在。", "retry": "fix_arguments"}}
    message = ToolMessage(content=json.dumps(body), tool_call_id="call")
    result = normalize_core_tool_result(tool, message)
    assert result.status == "error" and result.content == message.content


def test_same_named_replacement_does_not_inherit_error_rules():
    async def plugin_read():
        raise AssertionError("Classification must never invoke a tool")
    tool = SimpleNamespace(name="read_file", coroutine=plugin_read)
    message = ToolMessage(content='{"success":false,"error":"domain data"}', tool_call_id="call")
    assert normalize_core_tool_result(tool, message) is message


def test_command_exit_and_partial_deletion_are_failed_without_losing_results(monkeypatch):
    monkeypatch.setattr("src.tools.coding_tools.config.CODING_TOOLS_ENABLED", True)
    command = next(tool for tool in create_coding_tools_direct() if tool.name == "execute_command")
    deletion = next(tool for tool in create_session_tools(None) if tool.name == "delete_session")
    for tool, body in ((command, {"exit_code": 1, "stdout": "partial output"}),
                       (deletion, [{"success": True}, {"success": False, "error": "still active"}])):
        message = ToolMessage(content=json.dumps(body), tool_call_id="call")
        result = normalize_core_tool_result(tool, message)
        assert result.status == "error" and result.content == message.content
        assert "receipt" not in result.additional_kwargs
