"""A draining runtime refuses new assistant turns and reports the ones still running."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from src.agent import turn_activity
from src.agent.session_manager import SessionManager
from src.cron import scheduler as cron_scheduler
from src.roundtable.runner import RoundtableManager
from src.web import ws_handlers
from tests.test_checkpoint_stop import eventually
from tests.test_checkpoint_stop_web import Bus, Socket
from tests.test_session_checkpoint import build_session, install_saver, native_saver


IDLE = {"admitted_user_turns": 0, "active_invocations": 0, "quiescent": True}


@pytest.fixture
def runtime_mode(monkeypatch):
    state = {"accepting_new_tasks": True, "retry_after_seconds": 30}
    monkeypatch.setattr(turn_activity, "_execution_control", lambda: dict(state))

    def set_draining(draining: bool = True) -> None:
        state["accepting_new_tasks"] = not draining

    return set_draining


def test_draining_refuses_new_turns_and_counts_admitted_ones(runtime_mode):
    release = turn_activity.admit_user_turn()
    assert turn_activity.snapshot() == {**IDLE, "admitted_user_turns": 1, "quiescent": False}

    runtime_mode()
    with pytest.raises(turn_activity.RuntimeDraining) as refused:
        turn_activity.admit_user_turn()
    assert refused.value.code == "runtime_draining" and refused.value.retry_after_seconds == 30
    # A continuation is still counted so the drain waits for it, but never refused.
    with turn_activity.user_turn(refuse_when_draining=False):
        assert turn_activity.snapshot()["admitted_user_turns"] == 2

    release()
    release()
    assert turn_activity.snapshot() == IDLE


def test_session_invocation_is_reported_until_it_finishes(monkeypatch, tmp_path, runtime_mode):
    async def scenario():
        async with native_saver("sqlite", tmp_path) as saver:
            install_saver(monkeypatch, saver)
            started, release = asyncio.Event(), asyncio.Event()

            async def slow():
                started.set()
                await release.wait()
                return "done"

            tool = StructuredTool.from_function(coroutine=slow, name="slow", description="Fake running tool")
            session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[
                AIMessage(content="", tool_calls=[{"id": "slow-1", "name": "slow", "args": {}}]),
                AIMessage(content="finished"),
            ])
            running = asyncio.create_task(session.send_message("work", max_rounds=4))
            try:
                await asyncio.wait_for(started.wait(), 5)
                assert turn_activity.snapshot() == {**IDLE, "active_invocations": 1, "quiescent": False}
            finally:
                release.set()
                await asyncio.gather(running, return_exceptions=True)
            assert running.result() == "finished"
            assert turn_activity.snapshot() == IDLE

    asyncio.run(scenario())


def test_http_entries_refuse_new_turns_while_draining(monkeypatch, tmp_path, runtime_mode):
    from src import web_server

    async def scenario():
        session = build_session(monkeypatch, tmp_path)
        runtime = SessionManager()
        runtime.register_runtime_session(session)
        sent = []

        async def send(session_id, message):
            sent.append(message)
            return {"success": True}

        monkeypatch.setattr(runtime, "send_message_to_session", send)
        app = web_server.create_app()
        app.state.session_manager = runtime
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            path = f"/api/sessions/{session.session_id}/message"
            assert (await client.post(path, json={"message": "before"})).status_code == 200
            runtime_mode()
            response = await client.post(path, json={"message": "during"})
            assert response.status_code == 503 and response.headers["Retry-After"] == "30"
            assert response.json()["detail"] == {
                "code": "runtime_draining", "message": turn_activity.DRAINING_MESSAGE,
            }
        assert sent == ["before"]

    asyncio.run(scenario())


def test_ws_refuses_new_message_but_resumes_existing_turn_while_draining(monkeypatch, runtime_mode):
    calls, bus = [], Bus()

    async def process_message(_manager, session_id, content, *_args, **_kwargs):
        calls.append(("message", session_id, content))

    async def process_resume(_manager, session_id, *_args, **_kwargs):
        calls.append(("resume", session_id))

    runtime = SessionManager()
    runtime.register_runtime_session(build_plain_session("bound"))
    monkeypatch.setattr(ws_handlers, "event_bus", bus)
    monkeypatch.setattr(ws_handlers, "_process_session_message", process_message)
    monkeypatch.setattr(ws_handlers, "_process_checkpoint_resume", process_resume)
    runtime_mode()
    socket = Socket({"session_id": "bound"}, [
        {"type": "message", "content": "new work"}, {"type": "resume_checkpoint"},
    ])
    asyncio.run(ws_handlers.handle_chat_ws(socket, SimpleNamespace(session_manager=runtime)))

    assert calls == [("resume", "bound")]
    refused = [event for event in bus.events if event.get("code") == "runtime_draining"]
    assert refused == [{
        "type": "error", "code": "runtime_draining", "message": turn_activity.DRAINING_MESSAGE,
        "terminal": False, "session_id": "bound",
    }]
    assert turn_activity.snapshot() == IDLE


def build_plain_session(session_id):
    from src.agent.session import AgentSession
    return AgentSession(session_id=session_id, agent_type="test")


def test_cron_keeps_due_job_unrun_while_draining(monkeypatch, runtime_mode):
    job = SimpleNamespace(id="job-1", name="nightly")
    runs, saved = [], []

    async def run_job(_sessions, _jobs, due_job):
        runs.append(due_job.id)
        return None

    jobs = SimpleNamespace(
        load_jobs=lambda: [job],
        get_due_jobs=lambda loaded: (list(loaded), []),
        save_jobs=saved.append,
    )
    monkeypatch.setattr(cron_scheduler, "run_job", run_job)
    scheduler = cron_scheduler.CronScheduler(SimpleNamespace(), jobs)

    async def scenario():
        runtime_mode()
        await scheduler._tick()
        with pytest.raises(turn_activity.RuntimeDraining):
            await scheduler.run_job_now(job)
        assert runs == []
        runtime_mode(False)
        await scheduler._tick()

    asyncio.run(scenario())
    assert runs == ["job-1"] and turn_activity.snapshot() == IDLE


def test_roundtable_start_is_refused_while_draining(runtime_mode):
    manager = RoundtableManager()
    manager.sessions["table"] = SimpleNamespace(status="pending")
    runtime_mode()

    result = asyncio.run(manager.start("table"))

    assert result == {"success": False, "message": turn_activity.DRAINING_MESSAGE}
    assert manager._tasks == {}
