"""Initiators own their turn receipts; later inputs never replace old results."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json

import pytest
from langchain_core.messages import AIMessage

from src.agent.session import AgentSession
from src.agent.checkpoint_turns import result_saved
from src.agent.checkpoint_native_turns import find_workflow_turn, snapshot_output
from src.agent.session_checkpoint import CheckpointNotResumable
from src.workflow.definition import WorkflowNode, NodeExecutionState
from src.cron.checkpoint_history import redeliver_cron_result, settle_cron_history
from tests.test_checkpoint_cron_and_standalone import prepare_manager, real_cron_fixture
from tests.test_session_checkpoint import build_session, install_saver, native_saver, no_op
from tests.test_tool_input_recovery import ScriptedModel
from tests.test_workflow_task_recovery import _manager, _save_task
from tests.checkpoint_fork_fixtures import history_source


@pytest.mark.parametrize("backend", ["sqlite"])
def test_completed_unreceived_turns_use_exact_native_identity_and_ambiguous_fallback_fails_closed(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            source = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="old result"), AIMessage(content="new result")])
            source.runtime_scope = "workflow"
            source.workflow_id, source.task_id, source.node_id = "wf", "task", "writer"
            recipient = {"kind": "workflow", "attempt_count": 1, "rejection_count": 0}
            await source.send_message("old input", checkpoint_recipient=recipient)
            old_turn = source.session_checkpoint["turn_id"]
            old_cfg = deepcopy(source._checkpoint_config())
            await source.send_message("new internal input", checkpoint_recipient=recipient)
            assert await saver.aget_tuple(old_cfg) is not None and not result_saved(source)
            before = (tmp_path / f"{source.session_id}.json").read_bytes()
            state = NodeExecutionState(node_id="writer", status="running", session_id=source.session_id, attempt_count=1)
            with pytest.raises(CheckpointNotResumable, match="不唯一"):
                await find_workflow_turn(source, state, workflow_id="wf", task_id="task", node_id="writer")
            state.status, state.checkpoint_turn_id = "completed", old_turn
            snapshot = await find_workflow_turn(source, state, workflow_id="wf", task_id="task", node_id="writer")
            assert snapshot_output(snapshot) == "old result"
            assert (tmp_path / f"{source.session_id}.json").read_bytes() == before
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_cron_old_result_after_manual_turn_is_received_without_using_or_overwriting_manual_history(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            source = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="original Cron output"), AIMessage(content="manual output")])
            jobs, job = real_cron_fixture(monkeypatch, tmp_path, "old-cron")
            source._checkpoint_kind = "cron"
            source._checkpoint_cron_source = {"job_id": job.id, "session_id": source.session_id, "settled": False,
                "before_completed": 0, "before_last_run_at": None, "before_result_receipt": None}
            await source.send_message("scheduled input", checkpoint_recipient={"kind": "cron", "job_id": job.id})
            old = deepcopy(source._checkpoint_config())
            old_turn = source.session_checkpoint["turn_id"]
            await source.send_message("manual input")
            current = deepcopy(source._checkpoint_config())
            assert source.session_checkpoint["recipient"] == {"kind": "session"}
            assert result_saved(source) and await saver.aget_tuple(current) is None
            assert await saver.aget_tuple(old) is not None
            cold = AgentSession.load(source.session_id)
            runtime = prepare_manager(monkeypatch, ScriptedModel(responses=[]), [])
            runtime.register_runtime_session(cold)
            runtime._cron_job_manager = jobs
            before = deepcopy(cold.to_dict())
            receipt = await redeliver_cron_result(runtime, cold)
            assert receipt["reply"] == "original Cron output" and receipt["turn_id"] == old_turn
            persisted = jobs.load_jobs()[0]
            assert persisted.completed == 1 and persisted.last_result_receipt == {"session_id": source.session_id, "turn_id": old_turn}
            assert next((tmp_path / "cron/output/old-cron").glob("*.md")).read_text() == "original Cron output"
            after = cold.to_dict()
            for key in ("record", "context", "token_usage", "token_usage_calls", "token_usage_cumulative"):
                assert after.get(key) == before.get(key)
            assert cold.get_last_assistant_message() == "manual output"
            assert await saver.aget_tuple(old) is None and await saver.aget_tuple(current) is None
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_historical_workflow_result_delivery_uses_frozen_native_output_usage_without_saving_current_session(monkeypatch, tmp_path, backend):
    from src.workflow.failure_policy import RECOVERY_REISSUE_TRIGGER
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            source = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="old native output"), AIMessage(content="newer output")])
            source.runtime_scope = "workflow"
            source.workflow_id, source.task_id, source.node_id = "wf-retry", "task-retry", "writer"
            recipient = {"kind": "workflow", "attempt_count": 1, "rejection_count": 0}
            await source.send_message("old Workflow input", checkpoint_recipient=recipient)
            old_cfg, old_turn = deepcopy(source._checkpoint_config()), source.session_checkpoint["turn_id"]
            old_usage = (await source._checkpoint_snapshot()).values["session_usage"]
            await source.send_message("next internal input", checkpoint_recipient=recipient)
            new_cfg = deepcopy(source._checkpoint_config())
            runtime = prepare_manager(monkeypatch, ScriptedModel(responses=[]), [])
            runtime.register_runtime_session(source)
            manager = _manager(tmp_path, monkeypatch)
            manager._session_manager = manager._engine._session_manager = runtime
            runtime._workflow_manager = manager
            node = WorkflowNode(id="writer", agent_type="test", auto_flow=True,
                                enable_complete_node_task=False, output_variable="draft")
            task = _save_task(manager, task_status="running", node_status="running", node=node)
            state = task.node_states["writer"]
            state.session_id, state.checkpoint_turn_id = source.session_id, old_turn
            state.attempt_count, state.next_attempt_trigger = 1, RECOVERY_REISSUE_TRIGGER
            before = (tmp_path / f"{source.session_id}.json").read_bytes()
            async def forbidden(*args, **kwargs):
                pytest.fail("historical result delivery cannot save/project current Session")
            monkeypatch.setattr(source, "async_save", forbidden)
            monkeypatch.setattr(source, "refresh_checkpoint_projection", forbidden)
            result = await manager._engine._execute_node(manager._task_definition(task), node, state, tmp_path,
                workflow_id=task.workflow_id, task_id=task.task_id, node_states=task.node_states, parameter_values={})
            assert result.status == "completed" and result.outputs["draft"] == "old native output"
            assert result.checkpoint_turn_id == old_turn
            assert result.token_usage_calls == old_usage["token_usage_calls"]
            task.node_states["writer"] = result
            await manager._engine._save_task_state(task.workflow_id, task)
            assert (tmp_path / f"{source.session_id}.json").read_bytes() == before
            assert await saver.aget_tuple(old_cfg) is None
            assert await saver.aget_tuple(new_cfg) is not None
            assert source.get_last_assistant_message() == "newer output"
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_local_workflow_enqueue_binds_existing_task_node_recipient(monkeypatch, tmp_path, backend):
    # 审批驳回已改走原会话修正，其轮次绑定由 test_workflow_session_repair.py 覆盖。
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            runtime, target, workflow = await history_source(monkeypatch, tmp_path, "workflow")
            workflow._engine._session_manager = runtime
            task = workflow._load_task(target.workflow_id, target.task_id)
            task.status = "running"
            state = task.node_states["writer"]
            state.attempt_count, state.rejection_count = 2, 1
            workflow._save_task(task)
            expected = {"kind": "workflow", "workflow_id": task.workflow_id, "task_id": task.task_id,
                        "node_id": state.node_id, "attempt_count": 2, "rejection_count": 1}
            target.setup_graph(ScriptedModel(responses=[AIMessage(content="feedback result")]), [])
            main = AgentSession(session_type="main")
            runtime.register_runtime_session(main)
            target.parent_id = main.session_id
            other = AgentSession(session_type="main")
            runtime.register_runtime_session(other)
            denied = await runtime.route_message(other.session_id, target.session_id, "cross-tree input")
            assert denied["success"] is False and target.inbox.empty()
            accepted = await runtime.route_message(main.session_id, target.session_id, "local Workflow feedback")
            assert accepted["success"] is True
            message = await target.inbox.get()
            assert message.checkpoint_recipient == expected
            await target._process_message(message)
            snapshot = await target._checkpoint_snapshot()
            assert snapshot.values["metadata"]["turn_recipient"] == expected
            assert not result_saved(target) and await saver.aget_tuple(target._checkpoint_config()) is not None
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_cron_runner_receives_original_turn_after_live_manual_input(monkeypatch, tmp_path, backend):
    from src.cron.runner import run_job
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path)
            monkeypatch.setattr("src.agent.session._build_injection_content", lambda: ("", []))
            monkeypatch.setattr(AgentSession, "_check_and_compress_messages", lambda self: no_op())
            model = ScriptedModel(responses=[AIMessage(content="scheduled output"), AIMessage(content="later manual output")])
            runtime = prepare_manager(monkeypatch, model, [])
            jobs, job = real_cron_fixture(monkeypatch, tmp_path, "live-cron")
            create = runtime.create_sub_session
            saved = {}
            async def create_then_manual(**kwargs):
                result = await create(**kwargs)
                source = runtime.get_session(result["session_id"])
                await runtime._sub_tasks[source.session_id]
                saved.update(turn_id=source.session_checkpoint["turn_id"], config=deepcopy(source._checkpoint_config()))
                await source.send_message("manual next input")
                return result
            monkeypatch.setattr(runtime, "create_sub_session", create_then_manual)
            try:
                sid = await run_job(runtime, jobs, job)
                source = runtime.get_session(sid)
                assert job.last_status == "success" and job.completed == 1
                assert job.last_result_receipt == {"session_id": sid, "turn_id": saved["turn_id"]}
                assert next((tmp_path / "cron/output/live-cron").glob("*.md")).read_text() == "scheduled output"
                before = deepcopy(source.to_dict())
                jobs.save_jobs([job])
                await settle_cron_history(runtime, sid)
                after = source.to_dict()
                for key in ("record", "context", "token_usage", "token_usage_calls", "token_usage_cumulative"):
                    assert after.get(key) == before.get(key)
                assert source.get_last_assistant_message() == "later manual output" and model.position == 2
                assert await saver.aget_tuple(saved["config"]) is None
                assert await saver.aget_tuple(source._checkpoint_config()) is None
            finally:
                for session in runtime.sessions.values():
                    await session.stop_consumer()
    asyncio.run(scenario())
