"""History branches retain existing owner/entry/tool bounds across cold loads."""
from __future__ import annotations

import asyncio
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from src.agent.checkpoint_branches import CheckpointBranchError
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.web.api_routes import router
from src.web.ws_handlers import _build_session_snapshot
from tests.checkpoint_fork_fixtures import history_source
from tests.test_checkpoint_stop_web import Bus
from tests.test_session_checkpoint import install_saver, native_saver, no_op
from tests.test_tool_input_recovery import ScriptedModel


@pytest.mark.parametrize("backend", ["sqlite"])
def test_independent_business_tool_ceiling_survives_pending_failure_and_cold_resume(monkeypatch, tmp_path, backend):
    from collections import Counter
    from langchain_core.messages import ToolMessage
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            calls, committed = Counter(), asyncio.Event()
            original_put = saver.aput_writes
            async def observe(config, writes, task_id, task_path=""):
                await original_put(config, writes, task_id, task_path)
                if any(channel == "messages" and any(isinstance(message, ToolMessage) and message.tool_call_id == "own-good"
                    for message in (value if isinstance(value, list) else [value])) for channel, value in writes):
                    committed.set()
            monkeypatch.setattr(saver, "aput_writes", observe)
            async def business_a(key: str):
                calls[key] += 1
                if key == "bad" and calls[key] == 1:
                    await asyncio.wait_for(committed.wait(), 5)
                    raise RuntimeError("independent business tool failed")
                return f"own external effect {key}"
            async def business_b():
                pytest.fail("target default tools cannot expand the source ceiling")
            tool_a = StructuredTool.from_function(coroutine=business_a, name="business_a", description="Allowed fake write")
            tool_b = StructuredTool.from_function(coroutine=business_b, name="business_b", description="New target default")
            manager, source, workflow = await history_source(monkeypatch, tmp_path, "workflow", tools=[tool_a])
            before = (tmp_path / f"{source.session_id}.json").read_bytes()
            original = deepcopy(await saver.aget_tuple(source._checkpoint_config()))
            task_path = workflow._get_task_path(source.workflow_id, source.task_id)
            task = task_path.read_bytes()
            result = await manager.fork_session_checkpoint(source.session_id, source.record[-2]["id"])
            target = manager.get_session(result["session_id"])
            target._check_and_compress_messages = no_op
            manager._tool_assembler = SimpleNamespace(build=lambda *args, **kwargs: [tool_a, tool_b])
            target.setup_graph(ScriptedModel(responses=[AIMessage(content="", tool_calls=[
                {"id": "own-good", "name": "business_a", "args": {"key": "good"}},
                {"id": "own-bad", "name": "business_a", "args": {"key": "bad"}},
                {"id": "forbidden-extra", "name": "business_b", "args": {}}])]), [tool_a, tool_b])
            assert [tool.name for tool in target.tools] == ["business_a"]
            with pytest.raises(RuntimeError, match="independent business tool failed"):
                await target.send_message("own allowed tool writes", max_rounds=4)
            pending = await saver.aget_tuple(target._checkpoint_config())
            assert pending.pending_writes and calls == {"good": 1, "bad": 1}
            cold = AgentSession.load(target.session_id)
            cold.setup_graph(ScriptedModel(responses=[AIMessage(content="own tool continuation")]), [tool_a, tool_b])
            assert [tool.name for tool in cold.tools] == ["business_a"]
            assert await cold.resume_checkpoint() == "own tool continuation"
            assert calls == {"good": 1, "bad": 2}
            assert task_path.read_bytes() == task and (tmp_path / f"{source.session_id}.json").read_bytes() == before
            assert await saver.aget_tuple(source._checkpoint_config()) == original
            assert {message.tool_call_id for message in cold.lc_messages if isinstance(message, ToolMessage)} == {"own-good", "own-bad", "forbidden-extra"}
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_actual_registered_workflow_mutation_tools_are_removed(monkeypatch, tmp_path, backend):
    from src.tools.registry import ToolRegistry, register_all_tool_factories
    from src.agent.checkpoint_branch_access import CONTROL_TOOLS
    from src.tools.communication_tools import create_complete_task_tool, create_complete_node_task_tool, create_reject_upstream_tool
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            dummy = SessionManager()
            registry = ToolRegistry(str(tmp_path / "no-groups.json"))
            register_all_tool_factories(registry, mcp_client=SimpleNamespace(get_tools=lambda: []), session_manager=dummy)
            mutable = {"set_workflow_variable", "start_workflow_task", "approve_node", "create_and_attach_task", "stop_task", "retry_node", "skip_node"}
            assert mutable <= registry.get_factory_names() and mutable <= CONTROL_TOOLS
            source_tools = registry.instantiate_all(mutable | {"list_workflows"})
            source_tools += [create_complete_task_tool(dummy), create_complete_node_task_tool(dummy), create_reject_upstream_tool(dummy)]
            assert {tool.name for tool in source_tools} == mutable | {"list_workflows", "complete_task", "complete_node_task", "reject_upstream"}
            manager, source, workflow = await history_source(monkeypatch, tmp_path, "workflow", tools=source_tools)
            result = await manager.fork_session_checkpoint(source.session_id, source.record[-2]["id"])
            target = manager.get_session(result["session_id"])
            assert result["tool_allowlist"] == ["list_workflows"]
            manager._configure_branch_session(target)
            assert [tool.name for tool in target.tools] == ["list_workflows"]
            def never(*args, **kwargs):
                pytest.fail("an independent history Session cannot attach/start/mutate a Workflow Task")
            monkeypatch.setattr(workflow, "create_and_attach_task_for_session", never)
            dummy._workflow_manager = workflow
            target._check_and_compress_messages = no_op
            target.setup_graph(ScriptedModel(responses=[AIMessage(content="", tool_calls=[
                {"id": "injected-control", "name": "create_and_attach_task", "args": {"workflow_id": source.workflow_id}}]),
                AIMessage(content="ordinary independent reply")]), source_tools)
            assert [tool.name for tool in target.tools] == ["list_workflows"]
            await target.send_message("cannot gain control", max_rounds=4)
            assert not target.workflow_id and not target.task_id and not target.node_id
            cold = AgentSession.load(target.session_id)
            cold.setup_graph(ScriptedModel(responses=[]), source_tools)
            assert [tool.name for tool in cold.tools] == ["list_workflows"]
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_empty_inherited_prefix_with_lost_origin_cannot_become_legacy_public(monkeypatch, tmp_path, backend):
    from src.agent.checkpoint_branch_access import assert_branch_entry, generic_branch_visible
    from src.web import ws_handlers
    from tests.test_checkpoint_branch_web import BranchSocket
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, workflow = await history_source(monkeypatch, tmp_path, "workflow")
            result = await manager.fork_session_checkpoint(source.session_id, source.record[0]["id"])
            target = manager.get_session(result["session_id"])
            assert target.record == []
            data = deepcopy(target.to_dict())
            data.pop("session_checkpoint")
            damaged = AgentSession.from_dict(data)
            assert not generic_branch_visible(damaged)
            with pytest.raises(CheckpointBranchError, match="来源引用缺损"):
                assert_branch_entry(damaged)
            manager.register_runtime_session(damaged)
            for operation in (manager.list_session_checkpoint_branches(damaged.session_id),
                              manager.session_checkpoint_history(damaged.session_id),
                              manager.stop_checkpoint_session(damaged.session_id),
                              manager.resume_checkpoint_session(damaged.session_id),
                              damaged.send_message("cannot become public")):
                with pytest.raises(CheckpointBranchError, match="来源引用缺损"):
                    await operation
            app = FastAPI()
            app.include_router(router)
            app.state.session_manager = manager
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                assert (await client.get(f"/api/sessions/{damaged.session_id}")).status_code == 403
                assert (await client.post(f"/api/sessions/{damaged.session_id}/checkpoint-branches", json={"user_index": 1})).status_code == 403
            bus, socket = Bus(), BranchSocket(damaged.session_id)
            monkeypatch.setattr(ws_handlers, "event_bus", bus)
            await ws_handlers.handle_chat_ws(socket, SimpleNamespace(session_manager=manager))
            assert socket.closed == 1008 and bus.events[-1]["code"] == "session_entry_forbidden"
    asyncio.run(scenario())


@pytest.mark.parametrize("external_ref", ["history:" + "A" * 32, "history:" + "a" * 31, "History:" + "a" * 32, "history:" + "a" * 32 + ":legacy"])
def test_nonmatching_legacy_external_refs_do_not_infer_history_origin(external_ref):
    from src.agent.checkpoint_branch_access import assert_branch_entry, generic_branch_visible
    session = AgentSession(external_ref=external_ref)
    assert assert_branch_entry(session) is None
    assert generic_branch_visible(session)


@pytest.mark.parametrize("backend", ["sqlite"])
def test_internal_workflow_fails_closed_zero_state(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, workflow = await history_source(monkeypatch, tmp_path, "workflow")
            monkeypatch.setattr(workflow, "get_workflow_execution_policy", lambda _: "internal_only")
            before = deepcopy(source.to_dict())
            files = set(tmp_path.rglob("*.json"))
            native = deepcopy(await saver.aget_tuple(source._checkpoint_config()))
            with pytest.raises(PermissionError):
                await manager.fork_session_checkpoint(source.session_id, source.record[-2]["id"])
            assert source.to_dict() == before and set(tmp_path.rglob("*.json")) == files
            assert await saver.aget_tuple(source._checkpoint_config()) == native
    asyncio.run(scenario())


# Every damaged authority field fails closed. Both backends use the same
# reference validator.
@pytest.mark.parametrize("backend,broken", [
    ('sqlite', 'origin'),
    ('sqlite', 'access_entry'),
    ('sqlite', 'inherited'),
    ('sqlite', 'count'),
    ('sqlite', 'parent'),
    ('sqlite', 'runtime_kind'),
])
def test_security_reference_damage_never_uses_marker_degradation(monkeypatch, tmp_path, backend, broken):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, _ = await history_source(monkeypatch, tmp_path, "cron")
            result = await manager.fork_session_checkpoint(source.session_id, source.record[-2]["id"])
            target = manager.get_session(result["session_id"])
            data = deepcopy(target.to_dict())
            if broken == "origin":
                data["session_checkpoint"].pop("origin")
            elif broken == "inherited":
                data["record"][0].pop("inherited_from_session_id")
            elif broken == "count":
                data["session_checkpoint"]["origin"]["inherited_record_count"] = 0
            elif broken == "parent":
                data["parent_id"] = source.session_id
            elif broken == "runtime_kind":
                data["session_checkpoint_kind"] = "cron"
            else:
                data["session_checkpoint"]["origin"]["access_entry"] = "broken"
            damaged = AgentSession.from_dict(data)
            with pytest.raises((PermissionError, CheckpointBranchError)):
                await damaged.fork_checkpoint_branch("msg_00001", "cannot upgrade inherited")
            with pytest.raises((PermissionError, CheckpointBranchError)):
                _build_session_snapshot(damaged, bus=Bus())
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_related_nodes_are_individually_authorized_after_source_deletion(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, workflow = await history_source(monkeypatch, tmp_path, "workflow")
            first = await manager.fork_session_checkpoint(source.session_id, user_index=2)
            target = manager.get_session(first["session_id"])
            second = await manager.fork_session_checkpoint(source.session_id, user_index=2)
            forbidden = manager.get_session(second["session_id"])
            # A later ownership boundary remains independent of trace root IDs.
            forbidden.resource_owner = "other-owner"
            forbidden.session_checkpoint["origin"]["source_resource_owner"] = "other-owner"
            await forbidden.async_save(force=True, strict=True)
            manager._session_catalog.upsert_session(forbidden)
            await manager.delete_session(source.session_id)
            listed = await manager.related_sessions(target.session_id)
            assert {entry["session_id"] for entry in listed["sessions"]} == {target.session_id}
            with pytest.raises(CheckpointBranchError, match="入口绑定缺损"):
                await manager.open_related_session(target.session_id, forbidden.session_id)
            with pytest.raises(CheckpointBranchError, match="入口绑定缺损"):
                await manager.related_sessions(forbidden.session_id)
            app = FastAPI()
            app.include_router(router)
            app.state.session_manager = manager
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                assert (await client.get(f"/api/sessions/{forbidden.session_id}/related-sessions")).status_code == 403
    asyncio.run(scenario())
