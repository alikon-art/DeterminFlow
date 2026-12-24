"""P7 history contracts through the chat handler and Core HTTP routes."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
import json
import re
from threading import Event
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, WebSocketDisconnect
from langchain_core.messages import AIMessage, HumanMessage
from openai import InternalServerError

from src import config
from src.agent import session as session_module
from src.agent import session_lifecycle
from src.agent.session import AgentSession
from src.web import event_bus as event_bus_module
from src.web import ws_handlers
from src.web.api_routes import router
from src.web.event_bus import EventBus
from tests.test_checkpoint_cron_and_standalone import prepare_manager
from tests.test_session_checkpoint import install_saver, native_saver, no_op
from tests.test_tool_input_recovery import ScriptedModel


pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"

def entry(number, role, content, **extra):
    return {"id": f"msg_{number:05d}", "type": role, "content": content, **extra}


class Socket:
    def __init__(self, sid):
        self.query_params = {"session_id": sid}
        self.commands = asyncio.Queue()
        self.events = asyncio.Queue()

    async def accept(self):
        pass

    async def close(self, code):
        self.commands.put_nowait(None)

    async def receive_text(self):
        command = await self.commands.get()
        if command is None:
            raise WebSocketDisconnect()
        return json.dumps(command)

    async def send_text(self, value):
        self.events.put_nowait(json.loads(value))

    async def send(self, command, **fields):
        await self.commands.put({"type": command, "session_id": self.query_params["session_id"], **fields})

    async def receive(self):
        return await asyncio.wait_for(self.events.get(), 2)

    async def until(self, event_type):
        while (event := await self.receive())["type"] != event_type:
            pass
        return event


@asynccontextmanager
async def chat(app, sid):
    socket = Socket(sid)
    handler = asyncio.create_task(ws_handlers.handle_chat_ws(socket, app.state))
    assert (await socket.receive())["type"] == "snapshot"
    try:
        yield socket
    finally:
        await socket.commands.put(None)
        await asyncio.wait_for(handler, 2)


@asynccontextmanager
async def client(app):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
        yield http


@pytest.fixture
def history_web(monkeypatch, tmp_path):
    bus = EventBus()
    model = ScriptedModel(responses=[AIMessage(content="已检查文件"), AIMessage(content="已重新检查")])
    monkeypatch.setattr(event_bus_module, "event_bus", bus)
    monkeypatch.setattr(ws_handlers, "event_bus", bus)
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    monkeypatch.setattr(config, "SESSION_INDEX_ENABLED", False)
    for module in (session_module, session_lifecycle):
        monkeypatch.setattr(module, "SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(session_module, "_build_injection_content", lambda: ("", []))
    monkeypatch.setattr(AgentSession, "_check_and_compress_messages", no_op)

    manager = prepare_manager(monkeypatch, model, [])
    monkeypatch.setattr("src.core.llm_client.create_startup_llm", lambda **kwargs: model)
    app = FastAPI()
    app.include_router(router)
    app.state.session_manager = manager

    def add(sid="origin", *, title="项目入口", session_type="main", scope="interactive", graph=False):
        session = AgentSession(
            session_id=sid, task_description=title, agent_type="test", session_type=session_type,
            runtime_scope=scope, workspace_path="/work/demo", system_prompt="项目助手",
        )
        session.record = [entry(1, "user", "第一轮"), entry(2, "assistant", "第一轮回答"),
                          entry(3, "user", "第二轮"), entry(4, "assistant", "第二轮回答")]
        session._msg_counter = 4
        session._restore_lc_from_record()
        session._sync_context_snapshot(force=True)
        if graph:
            session.setup_graph(model, [])
        manager.register_runtime_session(session)
        return session

    yield SimpleNamespace(app=app, manager=manager, add=add, bus=bus, model=model, disk=tmp_path)
    for sid in manager.sessions:
        session_module._persistence_manager.unregister(sid)


def assert_error(response, status, code):
    assert response.status_code == status, response.text
    assert response.json()["detail"]["code"] == code


async def test_rewind_archives_tail_and_publishes_same_revision_to_all(history_web, monkeypatch):
    env = history_web
    session = env.add()
    session.status = "error"
    session.last_error = {"code": "unknown", "message": "模型调用失败"}
    session.failed_turn = {"failure_id": "failed"}
    session._safety_diagnostic_snapshot = list(session.lc_messages)
    session.moderation_recovery = {"pending": True}
    session.session_checkpoint = {"thread_id": "origin:turn", "turn_id": "turn", "record_offset": 0,
                                  "message_offset": 0, "result_saved_turn_id": "turn", "recipient": {"kind": "session"}}
    cleanup = []

    async def cleanup_turn(target, **_kwargs):
        cleanup.append(target.session_checkpoint["turn_id"])

    monkeypatch.setattr("src.agent.checkpoint_turns.cleanup_saved_turn", cleanup_turn)
    session.context["messages"].append({"role": "user", "content": "陈旧快照"})
    original = deepcopy(session.record)
    async with client(env.app) as http, chat(env.app, "origin") as first, chat(env.app, "origin") as second:
        response = await http.post("/api/sessions/origin/rewind", json={"message_id": "msg_00001"})
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload == {"success": True, "session_id": "origin", "removed_count": 4, "revision": 1,
                           "restored_input": {"content": "第一轮", "attachments": []}}
        pushed = await first.receive()
        assert await second.receive() == pushed
        assert pushed["type"] == "snapshot" and pushed["revision"] == payload["revision"]
        assert pushed["messages"] == [] and pushed["active_stream"] is None and pushed["status"] == "running"
        assert "failed_turn" not in pushed and "last_error" not in pushed
        await first.send("resync")
        resync = await first.receive()
        sampled_per_message = {"timestamp", "server_time"}
        assert {k: v for k, v in resync.items() if k not in sampled_per_message} == {
            k: v for k, v in pushed.items() if k not in sampled_per_message}
        server_time_text = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")
        assert server_time_text.fullmatch(pushed["server_time"])
        assert server_time_text.fullmatch(resync["server_time"])
    saved = json.loads((env.disk / "origin.json").read_text())
    assert saved["record"] == saved["context"]["messages"] == []
    assert saved["message_id_high_water"] == 4
    assert saved["rolled_back_turns"][0]["entries"] == original
    assert saved["rolled_back_turns"][0]["record_offset"] == 0
    assert saved["rolled_back_turns"][0]["operation_id"] and saved["rolled_back_turns"][0]["rolled_back_at"]
    assert not session.session_checkpoint and cleanup == ["turn"]
    assert session._safety_diagnostic_snapshot is session.moderation_recovery is None
    assert env.manager._session_catalog.get("origin").message_count == 0
    reloaded = AgentSession.load("origin")
    assert reloaded is not None and reloaded.record == [] and reloaded.context["messages"] == []
    reloaded.setup_graph(env.model, [])
    env.manager.register_runtime_session(reloaded)
    async with chat(env.app, "origin") as socket:
        await socket.send("message", content="重启后的输入")
        final = await socket.until("chain_end")
    assert final["messages"][0]["id"] == "msg_00005"


async def test_rewind_rejections_order_and_legacy_edit(history_web):
    env = history_web
    session = env.add()
    session.record[0].update(source="agent:other", name="agent_other")
    session.record[2]["source"] = "system"
    session.record.extend([entry(5, "user", "本人"), entry(6, "user", "代理", name="agent_other")])
    workflow = env.add("workflow", session_type="sub")
    workflow.workflow_id = "workflow-1"  # Legacy interactive label.
    workflow.task_id = "task-1"
    workflow.node_id = "node-1"
    session.status = "streaming"
    session.pending_tool_resolutions = {"pending": {}}
    async with client(env.app) as http:
        ordinary = (await http.get("/api/sessions/origin")).json()["runtime"]
        assert ordinary["capabilities"]["rewind"] and ordinary["capabilities"]["branching"]
        assert "history.rewind" in ordinary["declared_capabilities"]
        for bad in ({}, {"message_id": 1}):
            assert (await http.post("/api/sessions/origin/rewind", json=bad)).status_code == 422
        assert_error(await http.post("/api/sessions/workflow/rewind", json={"message_id": "missing"}),
                     409, "rewind_not_allowed")
        for mid in ("msg_00001", "msg_00003", "msg_00006", "msg_auto_1"):
            assert_error(await http.post("/api/sessions/origin/rewind", json={"message_id": mid}),
                         404, "message_not_found")
        assert_error(await http.post("/api/sessions/origin/rewind", json={"message_id": "msg_00005"}),
                     409, "session_busy")
        session.status = "running"
        assert_error(await http.post("/api/sessions/origin/rewind", json={"message_id": "msg_00005"}),
                     409, "checkpoint_resume_required")
        session.pending_tool_resolutions.clear()
        session.session_checkpoint = {"turn_id": "not-confirmed", "thread_id": "origin:not-confirmed"}
        assert_error(await http.post("/api/sessions/origin/rewind", json={"message_id": "msg_00005"}),
                     409, "checkpoint_resume_required")
        session.session_checkpoint = None
        session.record[4]["input_receipt"] = {"state": "preparing", "turn_id": "input"}
        assert_error(await http.post("/api/sessions/origin/rewind", json={"message_id": "msg_00005"}),
                     409, "checkpoint_resume_required")
    original = deepcopy(session.record)
    async with chat(env.app, "origin") as socket:
        await socket.send("edit_message", message_id="msg_00005", content="新内容")
        error = await socket.receive()
        assert error["code"] == "client_outdated" and error["terminal"] is False
        await socket.send("rewind_and_send", message_id="msg_00001", content="新内容")
        error = await socket.receive()
        assert error["code"] == "message_not_found" and error["terminal"] is False
        await socket.send("resync")
        current = await socket.receive()
        assert current["type"] == "snapshot" and current["revision"] == 0
    assert session.record == original and not session.rolled_back_turns


@pytest.mark.parametrize("failure", ["after_retry_ok", "after_retry_fails", "before_write", "unreadable"])
async def test_rewind_strict_save_reconciles_operation_id_and_keeps_revision(history_web, monkeypatch, failure):
    env = history_web
    session = env.add()
    path = env.disk / "origin.json"
    await session.async_save(force=True, strict=True)
    original = deepcopy(session.record)
    revision = session.storage_revision
    real_save = session.save
    normal_async_save = session.async_save
    attempts = []

    async def assert_no_recursive_lock(*args, **kwargs):
        assert not session._save_lock.locked()
        await normal_async_save(*args, **kwargs)

    def unreliable_save():
        assert session._save_lock.locked()
        attempts.append(session.rolled_back_turns[-1]["operation_id"])
        if failure.startswith("after") and len(attempts) == 1:
            real_save()
            # Simulate rename success followed by directory fsync failure.
            raise OSError("uncertain rename")
        if failure == "after_retry_ok":
            real_save()
            return
        if failure == "unreadable":
            path.write_text("{")
            session.storage_revision += 1
        raise OSError("injected disk failure")

    monkeypatch.setattr(session, "async_save", assert_no_recursive_lock)
    monkeypatch.setattr(session, "save", unreliable_save)
    async with client(env.app) as http:
        response = await http.post("/api/sessions/origin/rewind", json={"message_id": "msg_00003"})
    if failure == "after_retry_ok":
        assert response.status_code == 200 and env.bus.get_session_revision("origin") == 1
        assert len(attempts) == 2 and attempts[0] == attempts[1] and not session._save_dirty
    else:
        assert_error(response, 500, "save_failed")
        assert session._save_dirty and env.bus.get_session_revision("origin") == 0
    if failure.startswith("after"):
        saved = json.loads(path.read_text())
        assert session.record == saved["record"] == original[:2]
        assert session.rolled_back_turns[0]["operation_id"] == attempts[0]
        assert session.storage_revision == saved["storage_revision"] > revision
        assert len(attempts) == 2 and attempts[0] == attempts[1]
    else:
        assert session.record == original and not session.rolled_back_turns
        assert session.storage_revision == revision + (failure == "unreadable")
        if failure == "before_write":
            assert json.loads(path.read_text())["record"] == original
    assert env.manager.get_session("origin") is session


async def test_projection_cannot_restore_rewound_tail(history_web, monkeypatch):
    env = history_web
    session = env.add()
    session.session_checkpoint = {"thread_id": "origin:turn", "turn_id": "turn", "record_offset": 0,
                                  "message_offset": 0, "result_saved_turn_id": "turn"}
    reading, release = asyncio.Event(), asyncio.Event()

    async def stale_snapshot():
        reading.set()
        await release.wait()
        return SimpleNamespace(next=[], values={"messages": [HumanMessage(content="陈旧输入"),
                                                               AIMessage(content="陈旧回答")]})

    monkeypatch.setattr(session, "_checkpoint_snapshot", stale_snapshot)
    async with client(env.app) as http:
        detail = asyncio.create_task(http.get("/api/sessions/origin"))
        await asyncio.wait_for(reading.wait(), 2)
        try:
            result = await http.post("/api/sessions/origin/rewind", json={"message_id": "msg_00001"})
            assert result.status_code == 200, result.text
        finally:
            release.set()
        assert (await detail).json()["messages"] == []
    assert not session.record and session._msg_counter == 4 and not session.context["messages"]


async def test_receipt_projection_cannot_mutate_archived_input(history_web, monkeypatch):
    env = history_web
    session = env.add()
    session.record[2]["input_receipt"] = {"state": "preparing", "turn_id": "old-input"}
    reading, release = asyncio.Event(), asyncio.Event()

    class Saver:
        async def aget_tuple(self, _settings):
            if reading.is_set():
                return None
            reading.set()
            await release.wait()
            return SimpleNamespace(metadata={}, checkpoint={"channel_values": {
                "session_id": "origin", "metadata": {"checkpoint_turn_id": "old-input"},
            }})

    install_saver(monkeypatch, Saver())
    async with client(env.app) as http:
        detail = asyncio.create_task(http.get("/api/sessions/origin"))
        await asyncio.wait_for(reading.wait(), 2)
        try:
            result = await http.post("/api/sessions/origin/rewind", json={"message_id": "msg_00003"})
            assert result.status_code == 200, result.text
        finally:
            release.set()
        assert (await detail).json()["message_count"] == 2
    saved = json.loads((env.disk / "origin.json").read_text())
    assert saved["rolled_back_turns"] == session.rolled_back_turns
    assert saved["rolled_back_turns"][0]["entries"][0]["input_receipt"]["state"] == "not_received"


async def test_resync_during_failed_rewind_waits_for_reconciliation(history_web, monkeypatch):
    env = history_web
    session = env.add()
    saved_history = deepcopy(session.record)
    entering_disk = asyncio.Event()
    release_disk = Event()
    reading = asyncio.Event()
    loop = asyncio.get_running_loop()
    normal_wait = session.wait_for_history_write

    def fail_save():
        loop.call_soon_threadsafe(entering_disk.set)
        assert release_disk.wait(2)
        raise OSError("failed before replace")

    async def read_barrier():
        reading.set()
        await normal_wait()

    monkeypatch.setattr(session, "save", fail_save)
    async with client(env.app) as http, chat(env.app, "origin") as socket:
        monkeypatch.setattr(session, "wait_for_history_write", read_barrier)
        request = asyncio.create_task(http.post("/api/sessions/origin/rewind", json={"message_id": "msg_00001"}))
        try:
            await asyncio.wait_for(entering_disk.wait(), 2)
            await socket.send("resync")
            await asyncio.wait_for(reading.wait(), 2)
            assert socket.events.empty()
        finally:
            release_disk.set()
        assert_error(await request, 500, "save_failed")
        snapshot = await socket.receive()
        assert snapshot["type"] == "snapshot" and snapshot["revision"] == 0
        assert snapshot["messages"] == saved_history


async def test_delete_waits_for_rewind_writer_and_cannot_resurrect_session(history_web, monkeypatch):
    env = history_web
    session = env.add()
    entering_disk, deleting = asyncio.Event(), asyncio.Event()
    release_disk = Event()
    normal_save, normal_wait = session.save, session.wait_for_history_write
    loop = asyncio.get_running_loop()

    def blocked_save():
        loop.call_soon_threadsafe(entering_disk.set)
        assert release_disk.wait(2)
        normal_save()

    async def delete_barrier():
        deleting.set()
        await normal_wait()

    monkeypatch.setattr(session, "save", blocked_save)
    monkeypatch.setattr(session, "wait_for_history_write", delete_barrier)
    async with client(env.app) as http:
        url = "/api/sessions/origin"
        rewind = asyncio.create_task(http.post(url + "/rewind", json={"message_id": "msg_00003"}))
        try:
            await asyncio.wait_for(entering_disk.wait(), 2)
            deletion = asyncio.create_task(http.delete(url))
            await asyncio.wait_for(deleting.wait(), 2)
            assert not deletion.done()
        finally:
            release_disk.set()
        assert (await rewind).status_code == (await deletion).status_code == 200
        assert (await http.get(url)).status_code == 404
    assert not (env.disk / "origin.json").exists()


async def test_rewind_retains_legacy_branch_metadata_and_checkpoint_high_water(history_web):
    env = history_web
    original = env.add()
    payload = original.to_dict()
    metadata = {"branch_id": "only", "branches": {"only": {"last_message_id": "msg_00021"}},
                "last_message_id": "msg_00020", "tools": ["example"]}
    payload["session_checkpoint"] = {
        **metadata, "thread_id": "origin:turn", "turn_id": "turn", "record_offset": 0,
        "message_offset": 0, "result_saved_turn_id": "turn", "recipient": {"kind": "session"},
    }
    payload["message_id_high_water"] = 13
    payload["rolled_back_turns"] = [{"entries": [entry(17, "user", "先前归档")]}]
    session = AgentSession.from_dict(payload)
    env.manager.register_runtime_session(session)
    async with client(env.app) as http:
        response = await http.post("/api/sessions/origin/rewind", json={"message_id": "msg_00003"})
    assert response.status_code == 200, response.text
    saved = json.loads((env.disk / "origin.json").read_text())
    assert saved["session_checkpoint"] == metadata and saved["message_id_high_water"] == 21
    assert AgentSession.load("origin").session_checkpoint == metadata


async def test_rewind_automatically_confirms_completed_native_turn(history_web, monkeypatch):
    env = history_web
    from src.agent import checkpoint_turns
    async with native_saver("sqlite", env.disk) as saver:
        install_saver(monkeypatch, saver)
        session = env.add(graph=True)
        confirm = checkpoint_turns.acknowledge_turn_result
        async with chat(env.app, "origin") as socket:
            with monkeypatch.context() as patch:
                patch.setattr(checkpoint_turns, "acknowledge_turn_result", no_op)
                await socket.send("message", content="尚未确认的轮次")
                before = await socket.until("chain_end")
            assert checkpoint_turns.acknowledge_turn_result is confirm
            assert not checkpoint_turns.result_saved(session)
            checkpoint_config = session._checkpoint_config()
            assert await saver.aget_tuple(checkpoint_config) is not None
            target = next(item["id"] for item in before["messages"] if item["content"] == "尚未确认的轮次")
            async with client(env.app) as http:
                response = await http.post("/api/sessions/origin/rewind", json={"message_id": target})
            assert response.status_code == 200, response.text
            follow_ups = await socket.receive()
            assert follow_ups["type"] == "follow_ups"
            assert follow_ups["blocked"] == "checkpoint_pending"
            assert (await socket.receive())["messages"][-1]["content"] == "第二轮回答"
            assert session.session_checkpoint is None and await saver.aget_tuple(checkpoint_config) is None


class FailingGraph:
    async def astream_events(self, *_args, **_kwargs):
        yield {"event": "on_chat_model_stream", "data": {
            "chunk": SimpleNamespace(content="启动参数包括", additional_kwargs={}),
        }}
        request = httpx.Request("POST", "https://example.test")
        raise InternalServerError("service unavailable", response=httpx.Response(503, request=request), body=None)


async def test_edit_uses_normal_stream_failure_after_snapshot(history_web):
    env = history_web
    session = env.add()
    session.compiled_graph = FailingGraph()
    retained = deepcopy(session.record[:2])
    async with chat(env.app, "origin") as socket:
        await socket.send("rewind_and_send", message_id="msg_00003", content="只解释启动参数")
        events = [await socket.receive() for _ in range(6)]
    assert [event["type"] for event in events] == ["snapshot", "stream_start", "token", "error", "stream_end", "chain_end"]
    assert [event["revision"] for event in events] == list(range(1, 7))
    assert events[0]["messages"] == events[-1]["messages"] == retained
    assert events[3]["terminal"] is True and events[3]["failed_turn"]["retryable"] is True
    for terminal in events[-2:]:
        assert terminal["outcome"] == "failed" and terminal["session_status"] == "running"
        assert terminal["error"]["code"] == "service_unavailable"
        assert "generation_id" not in terminal
    assert session.record == retained
    assert {item["id"] for item in session.rolled_back_turns[0]["entries"]} == {"msg_00003", "msg_00004"}


async def test_workspace_file_send_edit_filter_and_rewind(history_web):
    env = history_web
    session = env.add(graph=True)
    attachments = [
        {"name": "a.py", "absolute_path": "/work/demo/src/a.py"},
        {"name": "outside.py", "absolute_path": "/work/shared/outside.py"},
        {"name": 'a"b.md', "absolute_path": '/work/demo/docs/a"b.md'},
    ]
    text = r'检查 @src/a.py @/work/shared/outside.py @"docs/a\"b.md"'
    assert session.workspace_path == "/work/demo"
    async with chat(env.app, "origin") as socket, client(env.app) as http:
        await socket.send("message", content=text, attachments=attachments)
        final = await socket.until("chain_end")
        original = next(item for item in final["messages"] if item["content"] == text)
        assert original["attachments"] == attachments
        edited = "再次检查 @src/a.py @/work/shared/outside.py.backup"
        await socket.send("rewind_and_send", message_id=original["id"], content=edited)
        assert (await socket.receive())["type"] == "snapshot"
        target = next(item for item in (await socket.until("chain_end"))["messages"] if item["content"] == edited)
        assert target["attachments"] == attachments[:1]
        response = await http.post("/api/sessions/origin/rewind", json={"message_id": target["id"]})
        assert response.status_code == 200
        assert response.json()["restored_input"] == {"content": edited, "attachments": attachments[:1]}


async def test_new_forks_use_plain_main_and_existing_source_authorization(history_web, monkeypatch):
    env = history_web
    source = env.add(title="项目入口（分叉）")
    source.record[0]["input_receipt"] = {"state": "preparing", "turn_id": "old-input"}
    source.record[1]["usage"] = {"count": 10}
    source.record.extend([
        entry(5, "assistant", "", tool_calls=[{
            "id": "unpaired", "type": "function", "function": {"name": "tool", "arguments": "{}"},
        }]),
        entry(6, "assistant", "第二轮末尾"),
        entry(7, "user", "未纳入分叉的下一轮"),
    ])
    source.model_params = {"temperature": 0.22}
    source.rolled_back_turns = [{"entries": [entry(20, "user", "旧归档")]}]
    original = deepcopy(source.to_dict())
    async with client(env.app) as http:
        user = await http.post("/api/sessions/origin/fork", json={"message_id": "msg_00003", "restore_to_draft": True})
        reply = await http.post("/api/sessions/origin/fork", json={"through_message_id": "msg_00005"})
        assert user.status_code == reply.status_code == 200, (user.text, reply.text)
        shared_keys = {"success", "session_id", "reply", "source_session_id", "source_message_id", "workspace_inherited"}
        assert set(user.json()) == shared_keys | {"restored_input"} and set(reply.json()) == shared_keys
        assert user.json()["restored_input"] == {"content": "第二轮", "attachments": []}
        assert user.json()["reply"] is None and reply.json()["workspace_inherited"] is True
        for raw, count in ((user.json(), 2), (reply.json(), 6)):
            sid = raw["session_id"]
            detail = (await http.get(f"/api/sessions/{sid}")).json()
            assert detail["session_id"] == sid and detail["type"] == "main" and detail["has_graph"]
            assert detail["runtime_scope"] == "interactive" and detail["task"] == "项目入口（分叉）"
            assert detail["agent_type"] == "test" and detail["model_params"] == source.model_params
            assert detail["workspace_path"] == source.workspace_path
            assert detail["source"] == {"session_id": "origin", "message_id": raw["source_message_id"],
                                        "title": original["task_description"], "available": True}
            assert detail["message_count"] == count
            assert detail["messages"][0]["input_receipt"]["state"] == "not_received"
            assert "usage" not in detail["messages"][1]
            assert all("inherited_from_session_id" not in item for item in detail["messages"])
            saved = json.loads((env.disk / f"{sid}.json").read_text())
            assert "session_checkpoint" not in saved and "rolled_back_turns" not in saved
            assert saved["message_id_high_water"] == count
            assert saved["forked_from"] == {"session_id": "origin", "message_id": raw["source_message_id"]}
            assert not any(message.get("tool_calls") for message in saved["context"]["messages"])
        assert source.to_dict() == original

        sid = user.json()["session_id"]
        allowed_source = (await http.get(f"/api/sessions/{sid}")).json()["source"]
        with monkeypatch.context() as patch:
            from src.web import checkpoint_branch_routes
            auth = checkpoint_branch_routes.assert_branch_entry

            def require_owner(session, **kwargs):
                if session is source:
                    raise PermissionError("原会话授权变更")
                return auth(session, **kwargs)

            patch.setattr(checkpoint_branch_routes, "assert_branch_entry", require_owner)
            assert (await http.get("/api/sessions/origin")).status_code == 403
            assert (await http.get(f"/api/sessions/{sid}")).json()["source"] == {
                **allowed_source, "available": False, "title": None}
        env.manager.sessions.pop("origin")
        env.manager._session_catalog.remove("origin")
        assert (await http.get(f"/api/sessions/{sid}")).json()["source"] == {
            **allowed_source, "available": False, "title": None}


async def test_fork_selector_errors_and_legacy_compatibility(history_web, monkeypatch):
    env = history_web
    source = env.add(title="")
    old_sub = env.add("sub", session_type="sub")
    old_sub.lifecycle_profile = "historical_conversation"
    wf = env.add("workflow", session_type="sub", scope="workflow")
    async with client(env.app) as http:
        for session in (old_sub, wf):
            url = f"/api/sessions/{session.session_id}"
            detail = (await http.get(url)).json()
            runtime = detail["runtime"]
            assert detail["source"] is None
            assert not runtime["capabilities"]["branching"] and not runtime["capabilities"]["rewind"]
            assert runtime["capabilities"]["compression"] and runtime["capabilities"]["interrupt"]
            assert runtime["unsupported_reasons"]["branching"] and runtime["unsupported_reasons"]["rewind"]
            assert_error(await http.post(url + "/fork", json={"through_message_id": "missing", "user_index": 0}),
                         400, "invalid_fork_request")
            assert_error(await http.post(url + "/fork", json={"through_message_id": "missing"}),
                         409, "branching_not_allowed")
        url = "/api/sessions/origin/fork"
        for invalid in (
            {"restore_to_draft": False, "message_id": "msg_00001"},
            {"restore_to_draft": True},
            {"restore_to_draft": True, "message_id": "msg_00001", "new_content": None},
            {"through_message_id": "msg_00004", "restore_to_draft": False},
        ):
            assert_error(await http.post(url, json=invalid), 400, "invalid_fork_request")
        assert_error(await http.post(url, json={}), 422, "message_required")
        assert_error(await http.post(url, json={"message_id": "msg_00001"}), 409, "checkpoint_disabled")
        source.status = "streaming"
        assert_error(await http.post(url, json={"through_message_id": "msg_00003"}), 404, "message_not_found")
        assert_error(await http.post(url, json={"through_message_id": "msg_00004"}), 409, "turn_not_finished")
        source.status = "running"
        draft = await http.post(url, json={"message_id": "msg_00001", "restore_to_draft": True})
        assert (await http.get(f"/api/sessions/{draft.json()['session_id']}")).json()["task"] == "第一轮（分叉）"

        monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", True)
        legacy = await http.post(url, json={"message_id": "msg_00003", "user_index": 1})
        assert legacy.status_code == 200, legacy.text
        payload = legacy.json()
        assert payload["source_message_id"] == "msg_00003" and payload["origin_kind"] == "standalone"
        assert payload["independent_history"] and "restored_input" not in payload
        assert env.manager.get_session(payload["session_id"]).session_type == "sub"


async def test_steer_id_is_rejected_by_history_operations(history_web, monkeypatch):
    env = history_web
    session = env.add()
    steer = entry(5, "user", "追加内容", input_kind="steer", follow_up_id="fu_mid")
    session.record.insert(2, steer)
    session._msg_counter = 5
    async with client(env.app) as http:
        for url, body in (
            ("rewind", {"message_id": steer["id"]}),
            ("fork", {"through_message_id": steer["id"]}),
            ("fork", {"message_id": steer["id"], "restore_to_draft": True}),
        ):
            assert_error(await http.post(f"/api/sessions/origin/{url}", json=body), 400, "invalid_message_type")
        with monkeypatch.context() as native:
            native.setattr(config, "SESSION_CHECKPOINT_ENABLED", True)
            response = await http.post("/api/sessions/origin/checkpoint-branches",
                                       json={"message_id": steer["id"], "new_content": "编辑"})
            assert_error(response, 400, "invalid_message_type")
    async with chat(env.app, "origin") as socket:
        await socket.send("rewind_and_send", message_id=steer["id"], content="编辑")
        assert (await socket.until("error"))["code"] == "invalid_message_type"
