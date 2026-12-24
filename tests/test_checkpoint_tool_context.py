"""Core plugin wrappers retain native and context-local tool-call identity."""
from __future__ import annotations

import asyncio
import threading
from typing import Annotated
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import InjectedToolCallId, StructuredTool
from langgraph.prebuilt import InjectedState, ToolRuntime

from src.core.graph_builder import build_graph
from src.core.tool_schema import provider_tool_schema
from src.session.context import get_session_context, set_session_context
from src.tools.registry import ToolRegistry
from tests.test_session_checkpoint import build_session, install_saver, native_saver
from tests.test_tool_input_recovery import ScriptedModel


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("sync", [False, True])
def test_plugin_wrapper_keeps_parallel_tool_ids_in_native_and_context_arguments(monkeypatch, tmp_path, backend, sync):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            observed = []
            sync_barrier = threading.Barrier(2)
            started = 0
            async_barrier = asyncio.Event()

            def record(value, tool_call_id):
                observed.append((value, tool_call_id, get_session_context()["tool_call_id"]))
                return "ok"

            def run_sync(value: str, tool_call_id: Annotated[str, InjectedToolCallId]):
                before = get_session_context()["tool_call_id"]
                sync_barrier.wait(timeout=5)
                assert get_session_context()["tool_call_id"] == before
                return record(value, tool_call_id)

            async def run_async(value: str, tool_call_id: Annotated[str, InjectedToolCallId]):
                nonlocal started
                before = get_session_context()["tool_call_id"]
                started += 1
                if started == 2:
                    async_barrier.set()
                await asyncio.wait_for(async_barrier.wait(), timeout=5)
                assert get_session_context()["tool_call_id"] == before
                return record(value, tool_call_id)

            raw = StructuredTool.from_function(
                **({"func": run_sync} if sync else {"coroutine": run_async}),
                name="plugin_effect", description="Fake plugin tool",
            )
            registry = ToolRegistry(tmp_path / "tool-groups.json")
            registry.register_from_structured_tool(raw, factory=lambda **_deps: raw, owner="fake-plugin")
            wrapped = registry.instantiate("plugin_effect")
            assert wrapped is not None
            assert "tool_call_id" not in provider_tool_schema(wrapped)["function"]["parameters"]["properties"]
            session = build_session(monkeypatch, tmp_path, tools=[wrapped], responses=[
                AIMessage(content="", tool_calls=[
                    {"id": "first-call", "name": wrapped.name, "args": {"value": "first"}},
                    {"id": "second-call", "name": wrapped.name, "args": {"value": "second"}},
                ]), AIMessage(content="finished"),
            ])
            set_session_context(tool_call_id="parent-value")
            assert await session.send_message("execute", max_rounds=4) == "finished"
            assert sorted(observed) == [
                ("first", "first-call", "first-call"), ("second", "second-call", "second-call"),
            ]
            assert "tool_call_id" not in get_session_context()
            registry.unregister_owner("fake-plugin")
            with pytest.raises(RuntimeError, match="不可用"):
                await wrapped.ainvoke({"name": wrapped.name, "id": "stale", "type": "tool_call", "args": {"value": "stale"}})
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_native_send_and_stage2_tools_receive_identical_injected_state(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            evidence = {}
            thread_prefix = f"state-{uuid4().hex}"
            for checkpointed in (False, True):
                observed = []
                started = set()
                both_started = asyncio.Event()

                async def inspect_state(
                    key: str, state: Annotated[dict, InjectedState],
                    field_session_id: Annotated[str, InjectedState("session_id")], runtime: ToolRuntime,
                ):
                    started.add(key)
                    if len(started) == 2:
                        both_started.set()
                    await asyncio.wait_for(both_started.wait(), timeout=5)
                    assert state == runtime.state
                    assert field_session_id == state["session_id"] == "state-probe-session"
                    assert state["remaining_rounds"] == 3
                    assert state["metadata"] == {"probe": "kept"}
                    assert state["agent_type"] == "test"
                    assert len(state["messages"]) == 2
                    assert isinstance(state["messages"][0], HumanMessage)
                    assert isinstance(state["messages"][1], AIMessage)
                    assert len(state["messages"][1].tool_calls) == 2
                    observed.append({
                        "key": key, "tool_call_id": runtime.tool_call_id,
                        "session_id": field_session_id, "remaining_rounds": state["remaining_rounds"],
                        "state_keys": sorted(state),
                        "messages": [(type(item).__name__, item.content) for item in state["messages"]],
                    })
                    return "verified"

                tool = StructuredTool.from_function(coroutine=inspect_state, name="inspect_state", description="Fake state tool")
                assert set(provider_tool_schema(tool)["function"]["parameters"]["properties"]) == {"key"}
                model = ScriptedModel(responses=[AIMessage(content="", tool_calls=[
                    {"id": "probe-a", "name": tool.name, "args": {"key": "a"}},
                    {"id": "probe-b", "name": tool.name, "args": {"key": "b"}},
                ]), AIMessage(content="done")])
                graph = build_graph(model, [tool], checkpointed=checkpointed).compile(checkpointer=saver)
                result = await graph.ainvoke({
                    "messages": [HumanMessage(content="original input")], "session_id": "state-probe-session",
                    "remaining_rounds": 4, "status": "running", "metadata": {"probe": "kept"},
                    "agent_type": "test", "session_usage": {},
                }, {"configurable": {"thread_id": f"{thread_prefix}-{checkpointed}"}}, durability="sync")
                assert result["messages"][-1].content == "done"
                assert len(observed) == 2
                evidence[checkpointed] = sorted(observed, key=lambda item: item["key"])
            assert evidence[False] == evidence[True]
    asyncio.run(scenario())


# --- Merged from test_checkpoint_mcp_tools.py ---
"""MCP forwards stable IDs as metadata and preserves invocation failures."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

import src.config as config
from src.agent.session import AgentSession
from src.mcp.client import MCPClient
from src.mcp.tool_adapter import create_mcp_tools
from src.session.context import set_session_context, tool_call_context
from tests.test_session_checkpoint import build_session, install_saver, native_saver
from tests.test_tool_input_recovery import ScriptedModel


def fake_mcp(remote):
    mcp = MCPClient()
    mcp.connections["fake"] = remote
    mcp._tool_routing["remote_write"] = "fake"
    mcp._tools = [{"name": "remote_write", "description": "Fake remote write", "server": "fake",
                   "input_schema": {"type": "object", "properties": {"value": {"type": "string"}},
                                    "required": ["value"]}}]
    return mcp


@pytest.mark.parametrize("backend", ["sqlite"])
def test_mcp_network_failure_resumes_same_native_call_with_unchanged_arguments(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            received = []
            async def remote_call(name, arguments, **options):
                received.append((name, dict(arguments), options))
                if len(received) == 1:
                    raise ConnectionError("fake disconnected transport")
                return SimpleNamespace(content=[SimpleNamespace(text="remote persisted result")])
            mcp = fake_mcp(SimpleNamespace(call_tool=remote_call))
            tools = create_mcp_tools(mcp)
            session = build_session(monkeypatch, tmp_path, tools=tools, responses=[AIMessage(content="", tool_calls=[
                {"id": "stable-remote-id", "name": "remote_write", "args": {"value": "original"}},
            ])])
            with pytest.raises(ConnectionError, match="disconnected transport"):
                await session.send_message("write", max_rounds=4)
            await session.async_save(force=True, strict=True)
            restored = AgentSession.load(session.session_id)
            restored.setup_graph(ScriptedModel(responses=[AIMessage(content="remote recovered")]), tools)
            assert await restored.resume_checkpoint() == "remote recovered"
            expected = ("remote_write", {"value": "original"}, {
                "meta": {"tool_call_id": "stable-remote-id", "idempotency_key": "stable-remote-id"},
            })
            assert received == [expected, expected]
            assert restored.session_checkpoint["turn_id"] == session.session_checkpoint["turn_id"]
            assert restored._checkpoint_recovery_info["unknown_tool_calls"] == [
                {"name": "remote_write", "tool_call_id": "stable-remote-id"},
            ]
    asyncio.run(scenario())


def test_mcp_disabled_error_contract_and_returned_business_result_are_preserved(monkeypatch):
    async def scenario():
        received = []
        async def remote_call(name, arguments, **options):
            received.append((name, arguments, options))
            raise ConnectionError("fake transport")
        mcp = fake_mcp(SimpleNamespace(call_tool=remote_call))
        set_session_context()
        monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
        assert json.loads(await mcp.call_tool("remote_write", {"value": "input"}))["error"]
        assert received == [("remote_write", {"value": "input"}, {})]

        monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", True)
        set_session_context(session=AgentSession(agent_type="test"))
        business_result = '{"error":"a returned business error must not be retried"}'
        async def returned_error(*_args, **_options):
            return SimpleNamespace(isError=True, content=[SimpleNamespace(text=business_result)])
        mcp.connections["fake"] = SimpleNamespace(call_tool=returned_error)
        with tool_call_context("business-id"):
            assert await mcp.call_tool("remote_write", {"value": "input"}) == business_result
        mcp.connections.clear()
        with pytest.raises(RuntimeError, match="未连接"):
            await mcp.call_tool("remote_write", {"value": "input"})
    asyncio.run(scenario())
