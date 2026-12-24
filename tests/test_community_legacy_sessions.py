"""旧的产品助手会话被隐藏并明确拒绝；删掉的会话参数和字段不再出现。"""

from __future__ import annotations

import asyncio
import inspect
import json
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
import pytest

import src.agent.session as session_module
import src.agent.session_lifecycle as lifecycle_module
from src.agent.checkpoint_branches import CheckpointBranchError
from src.agent.session import AgentSession
from src.agent.session_catalog import SessionMetadata
from src.agent.session_manager import SessionManager
from src.session.context import get_session_context
from src.session_index.models import now_microseconds, public_session, session_projection
from src.web import ws_handlers
from src.web.api_routes import router
from tests.test_checkpoint_branch_web import BranchSocket
from tests.test_checkpoint_stop_web import Bus
from tests.test_session_checkpoint import build_session

LEGACY = {
    "session_id": "assistant-1",
    "session_type": "sub",
    "status": "running",
    "agent_type": "default",
    "runtime_scope": "interactive",
    "lifecycle_profile": "detached_conversation",
    "resource_owner": "example-assistant",
    "external_ref": "conversation-1",
    "scope_hash": "scope-1",
    "model_id": "relay:old",
    "model_selection_mode": "explicit",
    "model_history_switched": True,
    "model_selection_before_input": {"turn_id": "t", "mode": "default", "model": "relay:older"},
    "session_checkpoint_kind": "plugin",
    "created_at": "2026-08-04T00:00:00.000000+00:00",
    "updated_at": "2026-08-04T00:00:01.000000+00:00",
    "record": [
        {"id": "msg_00001", "type": "user", "content": "旧问题", "model_context": {"chapter": 3}},
        {"id": "msg_00002", "type": "assistant", "content": "旧回答", "source_model_id": "relay:old"},
    ],
    "context": {"messages": [{"role": "user", "content": "旧问题"}, {"role": "assistant", "content": "旧回答"}]},
}
MESSAGE = "社区版不支持产品助手会话"


@pytest.fixture
def legacy_manager(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
    ordinary = {**LEGACY, "session_id": "ordinary-1", "lifecycle_profile": "task", "resource_owner": "",
                "external_ref": "", "scope_hash": "", "status": "completed"}
    for data in (LEGACY, ordinary):
        (tmp_path / f"{data['session_id']}.json").write_text(json.dumps(data), encoding="utf-8")
    manager = SessionManager()
    manager.load_sessions()
    yield manager
    for session_id in ("assistant-1", "ordinary-1"):
        session_module._persistence_manager.unregister(session_id)


def test_startup_and_lists_skip_product_assistant_sessions(legacy_manager, tmp_path):
    assert "assistant-1" not in legacy_manager.sessions
    app = FastAPI()
    app.state.session_manager = legacy_manager
    app.include_router(router)
    with TestClient(app) as client:
        assert [row["session_id"] for row in client.get("/api/sessions").json()["sessions"]] == ["ordinary-1"]
        assert "assistant-1" not in client.get("/api/sessions/tree").text
        opened = client.get("/api/sessions/ordinary-1")
        assert opened.status_code == 200
        assert [row["content"] for row in opened.json()["messages"]] == ["旧问题", "旧回答"]


def test_opening_a_product_assistant_session_is_refused_with_a_clear_message(legacy_manager, tmp_path, monkeypatch):
    before = (tmp_path / "assistant-1.json").read_bytes()
    app = FastAPI()
    app.state.session_manager = legacy_manager
    app.include_router(router)
    with TestClient(app) as client:
        base = "/api/sessions/assistant-1"
        for response in (
            client.get(base),
            client.get(f"{base}/system-prompt"),
            client.get(f"{base}/checkpoint-history"),
            client.post(f"{base}/message", json={"message": "继续"}),
            client.post(f"{base}/fork", json={"through_latest_answer": True}),
            client.post(f"{base}/rewind", json={"message_id": "msg_00001"}),
            client.post(f"{base}/resume-checkpoint"),
            client.post(f"{base}/stop-checkpoint"),
        ):
            assert response.status_code == 403, response.request.url
            detail = response.json()["detail"]
            assert detail["code"] == "session_entry_forbidden" and MESSAGE in detail["message"]

    async def scenario():
        session = legacy_manager.get_session("assistant-1")
        for operation in (session.send_message("继续"), session.enqueue("继续"), session.resume_checkpoint(),
                          legacy_manager.fork_session_checkpoint("assistant-1", user_index=1),
                          legacy_manager.fork_main_history("assistant-1", None, through_answer=True)):
            with pytest.raises(CheckpointBranchError, match=MESSAGE) as refused:
                await operation
            assert refused.value.code == "session_not_supported"
        bus, socket = Bus(), BranchSocket("assistant-1")
        monkeypatch.setattr(ws_handlers, "event_bus", bus)
        await ws_handlers.handle_chat_ws(socket, SimpleNamespace(session_manager=legacy_manager))
        assert socket.closed == 1008 and bus.events[-1]["code"] == "session_entry_forbidden"

    asyncio.run(scenario())
    assert (tmp_path / "assistant-1.json").read_bytes() == before


def test_an_index_row_written_before_this_edition_is_still_hidden():
    row = {**session_projection(LEGACY, source_path="sessions/assistant-1.json", source_revision=1),
           "indexed_at_us": now_microseconds(), "checkpoint_restricted": 0}
    metadata = SessionMetadata.from_index_row(public_session(row))
    assert metadata.checkpoint_restricted
    assert metadata.to_summary()["_checkpoint_restricted"] is True


def test_retired_fields_in_an_ordinary_session_are_ignored():
    data = {**LEGACY, "session_id": "ordinary-2", "lifecycle_profile": "task", "resource_owner": "",
            "external_ref": "", "scope_hash": "",
            "accepted_tool_resume": {"phase": "filled", "tool_call_ids": ["a"], "contents": {"a": "{}"}}}
    session = AgentSession.from_dict(data)
    session._restore_lc_from_record()
    assert [message.content for message in session.lc_messages] == ["旧问题", "旧回答"]
    saved = session.to_dict()
    for key in ("model_selection_mode", "model_history_switched", "model_selection_before_input",
                "accepted_tool_resume"):
        assert key not in saved
    assert [row["content"] for row in saved["record"]] == ["旧问题", "旧回答"]


REMOVED_PARAMETERS = {"invocation_context", "model_context"}


@pytest.mark.parametrize("entry", [
    AgentSession.send_message, AgentSession.resume_checkpoint, AgentSession.fork_checkpoint_branch,
    AgentSession._invoke_graph, SessionManager.fork_session_checkpoint,
])
def test_session_entries_no_longer_take_removed_parameters(entry):
    assert not REMOVED_PARAMETERS & set(inspect.signature(entry).parameters)


def test_tools_see_no_invocation_context(monkeypatch, tmp_path):
    seen = []

    async def probe():
        seen.append(dict(get_session_context()))
        return "ok"

    async def scenario():
        session = build_session(monkeypatch, tmp_path, tools=[
            StructuredTool.from_function(coroutine=probe, name="probe", description="Probe"),
        ], responses=[
            AIMessage(content="", tool_calls=[{"id": "call-1", "name": "probe", "args": {}}]),
            AIMessage(content="done"),
        ])
        assert await session.send_message("go", max_rounds=3) == "done"

    asyncio.run(scenario())
    assert seen[0]["runtime_scope"] == "interactive"
    assert "invocation_context" not in seen[0]
