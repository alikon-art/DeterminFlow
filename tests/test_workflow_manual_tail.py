"""Manual Workflow follow-ups execute in independent SIDs, including off mode."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

import src.config as config
from src.agent.session import AgentSession
from src.agent.checkpoint_turns import result_saved
from src.web.api_routes import router
from src.web import ws_handlers
from tests.checkpoint_fork_fixtures import history_source
from tests.test_checkpoint_stop_web import Bus
from tests.test_session_checkpoint import install_saver, native_saver
from tests.test_tool_input_recovery import ScriptedModel


def app_for(manager):
    app = FastAPI()
    app.include_router(router)
    app.state.session_manager = manager
    return app


@pytest.mark.parametrize("backend", ["sqlite"])
def test_http_original_forks_full_tail_then_three_target_rounds_clean_without_source_writes(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, workflow = await history_source(monkeypatch, tmp_path, "workflow")
            model = ScriptedModel(responses=[AIMessage(content=f"independent {number}") for number in range(4)])
            monkeypatch.setattr("src.core.llm_client.create_llm", lambda **kwargs: model)
            path = tmp_path / f"{source.session_id}.json"
            source_bytes, source_record = path.read_bytes(), deepcopy(source.record)
            task_path = workflow._get_task_path(source.workflow_id, source.task_id)
            task_bytes = task_path.read_bytes()
            async def forbidden(*args, **kwargs):
                pytest.fail("manual routing must not project or save the original SID")
            monkeypatch.setattr(source, "refresh_checkpoint_projection", forbidden)
            monkeypatch.setattr(source, "async_save", forbidden)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_for(manager)), base_url="http://test") as client:
                response = await client.post(f"/api/sessions/{source.session_id}/message", json={"message": "first new input"})
                assert response.status_code == 200, response.text
                result = response.json()
                target_id = result["target_session_id"]
                assert result["session_id"] == target_id != source.session_id
                assert result["source_position"] == "tail" and result["source_message_id"] == source_record[-1]["id"]
                assert result["source_session_id"] == source.session_id and result["origin_kind"] == "workflow"
                target = manager.get_session(target_id)
                assert [message.content for message in model.received_messages[0]][-5:] == ["old question", "old answer", "replace this", "original final", "first new input"]
                assert len(target.record) == len(source_record) + 2
                assert not target.workflow_id and not target.task_id and not target.node_id and target.parent_id is None
                assert all(tool.name != "complete_node_task" for tool in target.tools)
                assert target._on_node_complete is None and target._on_auto_complete is None
                assert target._llm_call_count == 1 and result_saved(target)
                assert await saver.aget_tuple(target._checkpoint_config()) is None
                for content in ("second input", "third input"):
                    reply = await client.post(f"/api/sessions/{target_id}/message", json={"message": content})
                    assert reply.status_code == 200 and reply.json()["success"], reply.text
                    target = manager.get_session(target_id)
                    assert result_saved(target) and await saver.aget_tuple(target._checkpoint_config()) is None
                assert target._llm_call_count == 3
                another = await client.post(f"/api/sessions/{source.session_id}/message", json={"message": "another independent input"})
                assert another.status_code == 200 and another.json()["target_session_id"] not in {target_id, source.session_id}
            assert path.read_bytes() == source_bytes and source.record == source_record
            assert task_path.read_bytes() == task_bytes
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("legacy", [False, True])
def test_auto_tail_off_cold_reuses_v1_tools_and_never_opens_saver(monkeypatch, tmp_path, backend, legacy):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, workflow = await history_source(monkeypatch, tmp_path, "workflow")
            async def safe():
                return "safe"
            tools = [StructuredTool.from_function(coroutine=safe, name="safe", description="safe"),
                     StructuredTool.from_function(coroutine=safe, name="complete_node_task", description="control")]
            source.session_checkpoint = None  # old off JSON has no tool inventory
            source.compiled_graph = None
            source.tools = []
            if legacy:
                source.runtime_scope, source.lifecycle_profile = "interactive", "historical_conversation"
            await source.async_save(force=True, strict=True)
            manager._tool_assembler.build = lambda *args, **kwargs: tools
            before = (tmp_path / f"{source.session_id}.json").read_bytes()
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
            async def forbidden(*args, **kwargs):
                pytest.fail("off auto-tail cannot access saver or mutate original JSON")
            monkeypatch.setattr(sys.modules["src.agent.checkpoint_storage"], "require_checkpoint_available", forbidden)
            monkeypatch.setattr(source, "async_save", forbidden)
            monkeypatch.setattr(source, "refresh_checkpoint_projection", forbidden)
            result = await manager.send_message_to_session(source.session_id, "off follow-up")
            target = manager.get_session(result["target_session_id"])
            assert result["origin_kind"] == "workflow" and target.get_last_assistant_message() == "independent reply"
            assert {tool.name for tool in target.tools} == {"safe"}
            assert not target.session_checkpoint.get("thread_id")
            assert (tmp_path / f"{source.session_id}.json").read_bytes() == before
            with pytest.raises(Exception) as caught:
                await manager.fork_session_checkpoint(source.session_id, user_index=1)
            assert caught.value.code == "checkpoint_disabled"
    asyncio.run(scenario())


# Active, downstream, policy, model and store failures have distinct recovery
# contracts.
@pytest.mark.parametrize("backend,failure", [
    ('sqlite', 'active'),
    ('sqlite', 'downstream'),
    ('sqlite', 'policy'),
    ('sqlite', 'model'),
    ('sqlite', 'store'),
])
def test_tail_failure_preserves_source_and_returns_target_when_execution_started(monkeypatch, tmp_path, backend, failure):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, workflow = await history_source(monkeypatch, tmp_path, "workflow")
            task = workflow._load_task(source.workflow_id, source.task_id)
            if failure == "active":
                task.status = "running"
            if failure == "downstream":
                from src.workflow.definition import NodeExecutionState
                task.node_states["downstream"] = NodeExecutionState(node_id="downstream", status="running")
            workflow._save_task(task)
            if failure == "policy":
                source.runtime_scope, source.lifecycle_profile = "interactive", "historical_conversation"
                monkeypatch.setattr(workflow, "get_workflow_execution_policy", lambda _wid: "internal_only")
            if failure == "model":
                monkeypatch.setattr("src.core.llm_client.create_llm", lambda **kwargs: ScriptedModel(responses=[]))
            if failure == "store":
                from src.agent.checkpoint_storage import CheckpointUnavailableError
                async def unavailable():
                    raise CheckpointUnavailableError("fake store unavailable")
                monkeypatch.setattr(sys.modules["src.agent.checkpoint_storage"], "require_checkpoint_available", unavailable)
            before = (tmp_path / f"{source.session_id}.json").read_bytes()
            before_task = workflow._get_task_path(source.workflow_id, source.task_id).read_bytes()
            before_ids = set(manager.sessions)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_for(manager)), base_url="http://test") as client:
                response = await client.post(f"/api/sessions/{source.session_id}/message", json={"message": "must route safely"})
            assert response.status_code == (403 if failure == "policy" else 503 if failure == "store" else 409), response.text
            detail = response.json()["detail"]
            if failure in {"model", "store"}:
                target_id = detail["target_session_id"]
                assert target_id != source.session_id and detail["source_session_id"] == source.session_id
                assert manager.get_session(target_id) is not None
                assert (tmp_path / f"{target_id}.json").exists()
                assert detail["code"] == ("checkpoint_unavailable" if failure == "store" else "checkpoint_branch_execution_failed")
            else:
                assert set(manager.sessions) == before_ids
                assert detail["code"] == ("session_entry_forbidden" if failure == "policy" else "task_running")
            assert (tmp_path / f"{source.session_id}.json").read_bytes() == before
            assert workflow._get_task_path(source.workflow_id, source.task_id).read_bytes() == before_task
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("fails", [False, True])
def test_ws_manual_tail_control_returns_new_identity_and_execution_events_use_target(monkeypatch, tmp_path, backend, fails):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, _workflow = await history_source(monkeypatch, tmp_path, "workflow")
            if fails:
                monkeypatch.setattr("src.core.llm_client.create_llm", lambda **kwargs: ScriptedModel(responses=[]))
            before = (tmp_path / f"{source.session_id}.json").read_bytes()
            bus, events, controls = Bus(), [], []
            monkeypatch.setattr(ws_handlers, "event_bus", bus)
            def make_callback(sid):
                async def emit(event):
                    events.append({**event, "session_id": sid})
                return emit
            manager._make_event_callback = make_callback
            async def control(event):
                controls.append(event)
            await ws_handlers._process_session_message(manager, source.session_id, "WS independent input", response_callback=control)
            target_id = controls[0]["target_session_id"]
            assert controls[0]["source_session_id"] == source.session_id
            assert controls[0]["session_id"] == target_id != source.session_id
            assert events and all(event["session_id"] == target_id for event in events)
            if fails:
                assert controls[0]["code"] == "checkpoint_branch_execution_failed"
                assert any(event["type"] == "error" for event in events)
            else:
                assert sum(event["type"] == "stream_end" for event in events) == 1
            assert (tmp_path / f"{source.session_id}.json").read_bytes() == before
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("terminal", ["failed", "stopped"])
def test_terminal_partial_workflow_tail_normalizes_history_without_source_execution(monkeypatch, tmp_path, backend, terminal):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, workflow = await history_source(monkeypatch, tmp_path, "workflow")
            task = workflow._load_task(source.workflow_id, source.task_id)
            task.status = task.node_states["writer"].status = terminal
            workflow._save_task(task)
            source.status = "error" if terminal == "failed" else "stopped"
            source.record.append({"id": "msg_00005", "type": "assistant", "content": "partial reply",
                "tool_calls": [{"id": "unfinished-call", "function": {"name": "source_side_effect", "arguments": "{}"}}]})
            source._msg_counter = 5
            source.pending_tool_resolutions = {"unfinished-call": {"status": "unknown"}}
            await source.async_save(force=True, strict=True)
            before = (tmp_path / f"{source.session_id}.json").read_bytes()
            task_bytes = workflow._get_task_path(source.workflow_id, source.task_id).read_bytes()
            model = ScriptedModel(responses=[AIMessage(content="independent recovery discussion")])
            monkeypatch.setattr("src.core.llm_client.create_llm", lambda **kwargs: model)
            result = await manager.send_message_to_session(source.session_id, "new independent input")
            target = manager.get_session(result["target_session_id"])
            assert target.get_last_assistant_message() == "independent recovery discussion" and model.position == 1
            assert target.record[:5][-1]["content"] == "partial reply"
            assert not target.pending_tool_resolutions and not target._on_node_complete
            assert all(not getattr(message, "tool_calls", []) for message in model.received_messages[0])
            assert (tmp_path / f"{source.session_id}.json").read_bytes() == before
            assert workflow._get_task_path(source.workflow_id, source.task_id).read_bytes() == task_bytes
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_legacy_workflow_history_control_and_resume_keep_original_task_owner(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, workflow = await history_source(monkeypatch, tmp_path, "workflow")
            source.runtime_scope, source.lifecycle_profile = "interactive", "historical_conversation"
            before = (tmp_path / f"{source.session_id}.json").read_bytes()
            calls = []
            async def owned(*args, **kwargs):
                calls.append((args, kwargs))
                return {"success": True, "session_id": source.session_id}
            async def forbidden(*args, **kwargs):
                pytest.fail("legacy original Workflow runtime cannot execute or save locally")
            monkeypatch.setattr(workflow, "resume_checkpoint_session", owned)
            monkeypatch.setattr(workflow, "stop_checkpoint_session", owned)
            monkeypatch.setattr(source, "resume_checkpoint", forbidden)
            monkeypatch.setattr(source, "stop_checkpoint", forbidden)
            monkeypatch.setattr(source, "async_save", forbidden)
            assert (await manager.resume_checkpoint_session(source.session_id))["success"]
            assert (await manager.stop_checkpoint_session(source.session_id))["success"]
            assert calls == [
                ((), {"workflow_id": source.workflow_id, "task_id": source.task_id,
                      "node_id": source.node_id, "session_id": source.session_id}),
                ((source.workflow_id, source.task_id, source.node_id, source.session_id), {}),
            ]
            assert (tmp_path / f"{source.session_id}.json").read_bytes() == before
    asyncio.run(scenario())
