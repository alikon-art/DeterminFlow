"""Initial Workflow identity is durable before its first input is scheduled.

The real save scheduler writes to a temporary JSON stub; no models, native
checkpoint stores, process executors, or index databases are opened here.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from src.agent.definition import AgentDefinition
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager


@pytest.fixture
def creation_runtime(monkeypatch, tmp_path):
    definition = AgentDefinition(
        agent_type="writer", description="initial persistence probe", tools=[],
        model="synthetic:writer", include_skills=False, include_rules=False,
    )
    monkeypatch.setattr("src.agent.definition.get_agent_definition", lambda _kind: definition)
    monkeypatch.setattr("src.agent.definition.get_default_agent_definition", lambda: definition)
    monkeypatch.setattr("src.core.llm_client.create_llm", lambda **_kwargs: object())

    async def preflight(**_kwargs):
        return None

    monkeypatch.setattr("src.agent.session_checkpoint.checkpoint_preflight", preflight)
    runtime = SimpleNamespace(
        manager=SessionManager(), events=[], save_requests=[], fail_save=False,
        on_created=None, on_first_input=None,
        path=lambda session_id: tmp_path / f"{session_id}.json",
    )
    runtime.manager._prompt_builder = SimpleNamespace(build=lambda *_args, **_kwargs: "frozen complete prompt")
    runtime.manager._tool_assembler = SimpleNamespace(build=lambda *_args, **_kwargs: [])
    runtime.manager._make_event_callback = lambda _session_id: None

    def setup(self, *, llm, tools):
        self.compiled_graph = llm
        self.tools = tools

    def start_consumer(self):
        runtime.events.append(("consumer", self.session_id))

    original_async_save = AgentSession.async_save

    async def request_save(self, **kwargs):
        runtime.save_requests.append((self.session_id, ("consumer", self.session_id) in runtime.events, kwargs))
        await original_async_save(self, **kwargs)

    def save(self):
        if runtime.fail_save:
            raise OSError("synthetic initial write failure")
        runtime.path(self.session_id).write_text(json.dumps(self.to_dict()), encoding="utf-8")
        runtime.events.append(("saved", self.session_id))

    def emit(event):
        if event.get("action") == "created":
            runtime.events.append(("created", event["session_id"]))
            if runtime.on_created is not None:
                runtime.on_created(event["session_id"])

    async def first_input(self, **_kwargs):
        runtime.events.append(("first_input", self.session_id))
        if runtime.on_first_input is not None:
            runtime.on_first_input(self.session_id)
        self.status = "completed"

    monkeypatch.setattr(AgentSession, "setup_graph", setup)
    monkeypatch.setattr(AgentSession, "start_consumer", start_consumer)
    monkeypatch.setattr(AgentSession, "async_save", request_save)
    monkeypatch.setattr(AgentSession, "save", save)
    monkeypatch.setattr(AgentSession, "send_message", first_input)
    monkeypatch.setattr("src.agent.session_manager._try_emit_event", emit)
    return runtime


async def _drain_first_input(manager, session_id):
    owner = manager._sub_tasks.get(session_id)
    if owner is not None:
        await owner


def test_new_workflow_session_is_saved_before_created_event_and_first_input(creation_runtime):
    runtime = creation_runtime
    observed = []

    def inspect(session_id):
        document = json.loads(runtime.path(session_id).read_text(encoding="utf-8"))
        observed.append({key: document[key] for key in (
            "session_id", "system_prompt", "workflow_id", "task_id", "node_id", "model_id",
        )})

    runtime.on_created = runtime.on_first_input = inspect

    async def scenario():
        result = await runtime.manager.create_sub_session(
            task_description="synthetic input", agent_type="writer", is_workflow_node=True,
            workflow_id="wf-initial", task_id="task-initial", node_id="writer",
        )
        assert result["success"]
        inspect(result["session_id"])
        await _drain_first_input(runtime.manager, result["session_id"])
        return result["session_id"]

    session_id = asyncio.run(scenario())
    assert observed == [{
        "session_id": session_id, "system_prompt": "frozen complete prompt",
        "workflow_id": "wf-initial", "task_id": "task-initial", "node_id": "writer",
        "model_id": "synthetic:writer",
    }] * 3
    assert runtime.events == [(phase, session_id) for phase in (
        "saved", "consumer", "created", "first_input",
    )]


@pytest.mark.parametrize("mode", ["interactive", "cron", "resume"])
def test_resume_and_other_sessions_keep_the_existing_initial_save_path(creation_runtime, monkeypatch, mode):
    runtime = creation_runtime

    async def scenario():
        kwargs = {"task_description": "synthetic input", "agent_type": "writer"}
        if mode == "cron":
            kwargs["checkpoint_kind"] = "cron"
        if mode == "resume":
            session = AgentSession(session_type="sub", agent_type="writer", workflow_id="wf-initial", task_id="task-initial")
            session.node_id = "writer"
            session.model_id = "synthetic:writer"
            session.system_prompt = "original persisted prompt"
            session.session_checkpoint = {"turn_id": "original-turn"}
            snapshot = SimpleNamespace(next=())

            async def read_snapshot(**_kwargs):
                return snapshot

            session.refresh_checkpoint_projection = session._checkpoint_snapshot = read_snapshot
            runtime.manager.register_runtime_session(session)
            session.save()
            runtime.events.clear()
            monkeypatch.setattr("src.agent.checkpoint_turns.native_turn_complete", lambda *_args: True)
            kwargs.update(is_workflow_node=True, workflow_id="wf-initial", task_id="task-initial", node_id="writer",
                resume_session_id=session.session_id)

        result = await runtime.manager.create_sub_session(**kwargs)
        assert result["success"]
        session_id = result["session_id"]
        assert runtime.events == [("consumer", session_id), ("created", session_id)]
        assert runtime.save_requests == [(session_id, True, {})]
        await _drain_first_input(runtime.manager, session_id)
        if mode == "resume":
            assert result["session_id"] == session.session_id
            assert session.system_prompt == "original persisted prompt"
            assert json.loads(runtime.path(session_id).read_text())["system_prompt"] == "original persisted prompt"
            assert runtime.events == [("consumer", session_id), ("created", session_id)]
        else:
            assert not runtime.path(session_id).exists()
            assert runtime.events[-1] == ("first_input", session_id)

    asyncio.run(scenario())


def test_new_workflow_initial_save_failure_does_not_start_or_schedule_execution(creation_runtime):
    runtime = creation_runtime
    runtime.fail_save = True

    async def scenario():
        with pytest.raises(OSError, match="synthetic initial write failure"):
            await runtime.manager.create_sub_session(
                task_description="synthetic input", agent_type="writer", is_workflow_node=True,
                workflow_id="wf-initial", task_id="task-initial", node_id="writer",
            )
        assert runtime.events == []
        assert runtime.manager._sub_tasks == {}
        assert len(runtime.manager.sessions) == 1
        session = next(iter(runtime.manager.sessions.values()))
        assert (session.workflow_id, session.task_id, session.node_id) == ("wf-initial", "task-initial", "writer")
        assert session._consumer_task is None and not session.invocation_active
        assert runtime.manager._session_catalog.get(session.session_id) is not None
        assert not runtime.path(session.session_id).exists()

        # The registered owner is retained after initialization failure. Existing
        # Task cleanup can find it by identity even without a returned Session ID.
        runtime.fail_save = False
        released = await runtime.manager.release_workflow_task_sessions("wf-initial", "task-initial")
        assert released == {"matched": 1, "released": 1, "retained": 0}
        assert session.session_id not in runtime.manager.sessions
        assert runtime.path(session.session_id).exists()

    asyncio.run(scenario())
