"""Session menu backend: a conversation's own title, its pin, archiving it now and forking its latest answer."""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import src.agent.session as session_module
import src.agent.session_lifecycle as lifecycle_module
import src.storage_retention.service as service_module
from src.agent.session import AgentSession
from src.agent.session_catalog import SessionMetadata
from src.agent.session_manager import SessionManager
from src.agent.session_storage import _chat_viewers
from src.agent.turn_activity import RuntimeDraining
from src.session_index.models import session_projection
from src.storage_retention.archive import find_archive, read_package
from src.storage_retention.service import ArchiveRefused
from src.web.api_routes import router
from tests.test_session_history_web import anyio_backend, assert_error, client, entry, history_web  # noqa: F401
from tests.test_storage_retention import (  # noqa: F401  (root and the frozen service clock are fixtures)
    FRESH, OLD, _service_clock_at_now, _whole_task, root,
)
from tests.test_storage_retention_chat import _chat, _controller, _conversation


@pytest.fixture(autouse=True)
def _own_flush_registry(monkeypatch):
    """Sessions another test loaded under the same ids must not count as a different owner here."""
    monkeypatch.setattr(session_module._persistence_manager, "_sessions", {})


def _app(manager, service=None) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.state.session_manager = manager
    app.state.storage_retention = service
    return TestClient(app)


def _catalog_manager() -> SessionManager:
    """Sessions stay on disk until a request loads one."""
    manager = SessionManager()
    manager.load_sessions(hot_runtime_scope="catalog")
    return manager


def _saved(root, session_id: str) -> dict:
    return json.loads((root.sessions_dir / f"{session_id}.json").read_text(encoding="utf-8"))


def _pins_file(root):
    return root.data_dir / "session_pins.json"


def _tasks(manager) -> dict[str, tuple[str, str | None]]:
    """``(task, pinned_at)`` per session, the same in both lists."""
    every = {item["session_id"]: (item["task"], item["pinned_at"]) for item in manager.get_session_summaries()}
    mains = {item["session_id"]: (item["task"], item["pinned_at"]) for item in manager.get_main_session_summaries()}
    assert {sid: value for sid, value in every.items() if sid in mains} == mains
    return every


# ---- rename ----------------------------------------------------------------

def test_rename_saves_the_title_without_counting_as_activity(root, monkeypatch):
    _chat(root, "chat-1", title="重构登录流程")
    events = []
    monkeypatch.setattr(lifecycle_module, "_try_emit_event", events.append)
    manager = _catalog_manager()

    with _app(manager) as http:
        response = http.patch("/api/sessions/chat-1", json={"title": "  登录改版  "})
        detail = http.get("/api/sessions/chat-1").json()

    assert response.status_code == 200, response.text
    assert response.json() == {"session_id": "chat-1", "task": "登录改版", "custom_title": "登录改版",
                               "pinned_at": None}
    saved = _saved(root, "chat-1")
    assert (saved["custom_title"], saved["task_description"], saved["updated_at"]) == ("登录改版", "重构登录流程", OLD)
    assert detail["task"] == "登录改版"
    assert _tasks(manager)["chat-1"] == ("登录改版", None)
    assert events == [{"type": "session_update", "action": "updated", "session_id": "chat-1"}]


def test_an_empty_or_null_title_restores_the_automatic_one(root):
    _chat(root, "chat-1", title="重构登录流程")
    manager = _catalog_manager()

    with _app(manager) as http:
        for cleared in ("", None):
            assert http.patch("/api/sessions/chat-1", json={"title": "登录改版"}).status_code == 200
            response = http.patch("/api/sessions/chat-1", json={"title": cleared})
            assert response.json()["task"] == "重构登录流程" and response.json()["custom_title"] is None
            assert "custom_title" not in _saved(root, "chat-1")


def test_a_title_longer_than_100_characters_is_refused(root):
    _chat(root, "chat-1", title="重构登录流程")
    manager = _catalog_manager()

    with _app(manager) as http:
        # Surrounding blanks do not count.
        assert http.patch("/api/sessions/chat-1", json={"title": f" {'长' * 100} "}).status_code == 200
        before = (root.sessions_dir / "chat-1.json").read_bytes()
        assert_error(http.patch("/api/sessions/chat-1", json={"title": "长" * 101}), 400, "title_too_long")

    assert (root.sessions_dir / "chat-1.json").read_bytes() == before


def test_only_a_saved_conversation_is_renamed_or_pinned(root):
    _chat(root, "chat-1")
    _chat(root, "chat-1-helper", session_type="sub", parent_id="chat-1")
    _chat(root, "plugin-main", resource_owner="bishu-novel")
    manager = _catalog_manager()
    manager.register_runtime_session(AgentSession(session_id="draft", session_type="main",
                                                  runtime_scope="interactive"))

    with _app(manager) as http:
        for session_id in ("chat-1-helper", "plugin-main"):
            for body in ({"title": "新标题"}, {"pinned": True}):
                assert_error(http.patch(f"/api/sessions/{session_id}", json=body), 409, "not_chat_root")
        assert http.patch("/api/sessions/draft", json={"pinned": True}).status_code == 404
        assert http.patch("/api/sessions/missing", json={"pinned": True}).status_code == 404
        assert http.patch("/api/sessions/chat-1", json={}).status_code == 422

    assert not _pins_file(root).exists()


# ---- pins and the session list -----------------------------------------------

def test_the_list_shows_titles_and_pins_of_loaded_and_unloaded_conversations(root):
    _chat(root, "chat-hot", title="原任务甲", custom_title="自定义甲")
    _chat(root, "chat-cold", title="原任务乙", custom_title="自定义乙")
    _chat(root, "chat-plain", title="原任务丙")
    _pins_file(root).write_text(json.dumps({"version": 1, "pins": {
        "chat-hot": "2026-12-01T00:00:00.000+00:00", "chat-cold": "2026-12-02T00:00:00.000+00:00",
        "gone": "2026-12-03T00:00:00.000+00:00"}}), encoding="utf-8")
    pins_before = _pins_file(root).read_bytes()
    manager = _catalog_manager()
    assert manager.get_session("chat-hot") is not None and "chat-cold" not in manager.sessions

    assert _tasks(manager) == {
        "chat-hot": ("自定义甲", "2026-12-01T00:00:00.000+00:00"),
        "chat-cold": ("自定义乙", "2026-12-02T00:00:00.000+00:00"),
        "chat-plain": ("原任务丙", None),
    }
    # A record whose session cannot be found is only left out of the list.
    assert _pins_file(root).read_bytes() == pins_before
    # An index-backed list reads the same title from the projection.
    row = session_projection(_saved(root, "chat-cold"), source_path="sessions/chat-cold.json", source_revision=1)
    assert row["title"] == "自定义乙" and SessionMetadata.from_index_row(row).task == "自定义乙"


def test_pinning_is_listed_kept_on_repeat_and_dropped_with_the_session(root):
    _chat(root, "chat-1")
    _chat(root, "chat-2")
    manager = _catalog_manager()

    with _app(manager) as http:
        pinned_at = http.patch("/api/sessions/chat-1", json={"pinned": True}).json()["pinned_at"]
        assert datetime.fromisoformat(pinned_at).utcoffset() == timedelta(0)
        assert http.patch("/api/sessions/chat-1", json={"pinned": True}).json()["pinned_at"] == pinned_at
        assert {sid: pin for sid, (_task, pin) in _tasks(manager).items()} == {"chat-1": pinned_at, "chat-2": None}
        assert http.patch("/api/sessions/chat-1", json={"pinned": False}).json()["pinned_at"] is None
        assert http.patch("/api/sessions/chat-2", json={"pinned": True}).status_code == 200
        assert http.delete("/api/sessions/chat-2").status_code == 200

    assert json.loads(_pins_file(root).read_text(encoding="utf-8")) == {"version": 1, "pins": {}}


def test_an_unreadable_pins_file_shows_nothing_pinned_and_is_never_written_over(root):
    _chat(root, "chat-1", title="重构登录流程")
    _pins_file(root).write_text("{not json", encoding="utf-8")
    manager = _catalog_manager()

    with _app(manager) as http:
        assert_error(http.patch("/api/sessions/chat-1", json={"pinned": True}), 409, "pins_unreadable")
        # Renaming does not need the pins.
        renamed = http.patch("/api/sessions/chat-1", json={"title": "登录改版"})

    assert renamed.status_code == 200 and renamed.json()["pinned_at"] is None
    assert _tasks(manager) == {"chat-1": ("登录改版", None)}
    assert _pins_file(root).read_text(encoding="utf-8") == "{not json"


# ---- archive now -------------------------------------------------------------

def test_archive_now_packs_a_recent_conversation_while_every_switch_is_off(root, monkeypatch):
    originals = _conversation(root, stamp=FRESH, with_task=False)
    _chat(root, "chat-other")
    service, manager, _activated = _controller(root, monkeypatch)
    manager.session_pins().set_pinned("chat-1", True)
    asyncio.run(service.archives_page(offset=0, limit=50))

    with _app(manager, service) as http:
        response = http.post("/api/sessions/chat-1/archive")

    assert response.status_code == 200, response.text
    assert response.json() == {"archived": True, "unit_id": "chat.chat-1",
                               "session_ids": ["chat-1", "chat-1-helper"], "delete_at": None}
    assert not any(path.exists() for path in originals)
    assert [item["unit_id"] for item in asyncio.run(service.archives_page(offset=0, limit=50))["items"]] == [
        "chat.chat-1"]
    assert manager.session_pins().pins() == {}
    assert set(_tasks(manager)) == {"chat-other"}


def test_archive_now_tells_when_automatic_deletion_will_remove_it(root, monkeypatch):
    _conversation(root, stamp=OLD, with_task=False)
    service, _manager, _activated = _controller(root, monkeypatch, chat_auto_delete=True, chat_delete_days=30)

    result = asyncio.run(service.archive_now("chat-1"))

    assert result["delete_at"] == (datetime.fromisoformat(OLD) + timedelta(days=30)).isoformat()


def test_archive_now_refuses_a_conversation_with_a_workflow_task(root, monkeypatch):
    originals = _conversation(root)
    service, manager, _activated = _controller(root, monkeypatch)

    with _app(manager, service) as http:
        response = http.post("/api/sessions/chat-1/archive")
        helper = http.post("/api/sessions/chat-1-helper/archive")

    assert_error(response, 409, "task_reference")
    assert response.json()["detail"]["message"] == "会话关联了工作流任务，暂不能归档"
    assert_error(helper, 409, "not_chat_root")
    assert all(path.read_bytes() == raw for path, raw in originals.items())


def test_archive_now_refuses_at_once_while_an_automatic_pass_runs(root, monkeypatch):
    _conversation(root, with_task=False)
    service, _manager, _activated = _controller(root, monkeypatch)

    async def scenario():
        async with service._lock:
            with pytest.raises(ArchiveRefused) as refused:
                await asyncio.wait_for(service.archive_now("chat-1"), 1)
        return refused.value.code

    assert asyncio.run(scenario()) == "busy"
    assert (root.sessions_dir / "chat-1.json").exists()


def test_archive_now_refuses_while_the_runtime_drains(root, monkeypatch):
    _conversation(root, with_task=False)
    service, _manager, _activated = _controller(root, monkeypatch)

    def draining():
        raise RuntimeDraining(5)

    monkeypatch.setattr(service_module, "ensure_accepting_user_turns", draining)
    with pytest.raises(ArchiveRefused) as refused:
        asyncio.run(service.archive_now("chat-1"))

    assert refused.value.code == "draining"
    assert (root.sessions_dir / "chat-1.json").exists()


def test_archive_now_refuses_running_work_without_saving_it(root, monkeypatch):
    _conversation(root, with_task=False)
    service, manager, _activated = _controller(root, monkeypatch)
    session = manager.sessions["chat-1"]
    session.status = "streaming"
    session.record.append(entry(9, "assistant", "生成中"))
    session._save_dirty = True
    before = (root.sessions_dir / "chat-1.json").read_bytes()

    with pytest.raises(ArchiveRefused) as refused:
        asyncio.run(service.archive_now("chat-1"))

    assert refused.value.code == "session_busy"
    assert (root.sessions_dir / "chat-1.json").read_bytes() == before and session._save_dirty


def test_archive_now_saves_and_packs_what_exists_only_in_memory(root, monkeypatch):
    _conversation(root, with_task=False)
    service, manager, _activated = _controller(root, monkeypatch)
    manager.sessions["chat-1"].record.append(entry(9, "assistant", "未落盘的回答"))
    manager.sessions["chat-1"]._save_dirty = True
    sub = AgentSession(session_id="chat-1-new", session_type="sub", parent_id="chat-1",
                       runtime_scope="interactive", task_description="刚派出的子任务")
    sub.status = "completed"
    manager.register_runtime_session(sub)
    assert not (root.sessions_dir / "chat-1-new.json").exists()

    result = asyncio.run(service.archive_now("chat-1"))

    assert result["session_ids"] == ["chat-1", "chat-1-helper", "chat-1-new"]
    assert not any(root.sessions_dir.glob("chat-1*.json"))
    _manifest, contents = read_package(find_archive(root.archive_dir, "chat.chat-1"))
    root_record = json.loads(contents["sessions/chat-1.json"])["record"]
    assert root_record[-1]["content"] == "未落盘的回答"
    assert json.loads(contents["sessions/chat-1-new.json"])["parent_id"] == "chat-1"


def test_archive_now_waits_briefly_for_a_window_that_is_closing(root, monkeypatch):
    _conversation(root, with_task=False)
    service, _manager, _activated = _controller(root, monkeypatch)

    async def scenario():
        _chat_viewers["chat-1"] += 1
        asyncio.get_running_loop().call_later(0.2, _chat_viewers.pop, "chat-1", None)
        try:
            return await service.archive_now("chat-1")
        finally:
            _chat_viewers.pop("chat-1", None)

    assert asyncio.run(scenario())["archived"] is True


# ---- automatic storage management --------------------------------------------

def test_a_pinned_conversation_is_left_alone_by_automatic_archiving(root, monkeypatch):
    _conversation(root, with_task=False)
    pinned = _conversation(root, "chat-2", with_task=False)
    service, manager, _activated = _controller(root, monkeypatch, chat_auto_archive=True)
    manager.session_pins().set_pinned("chat-2", True)

    result = asyncio.run(service.run_once(trigger="schedule"))

    assert (result["archived"], result["skipped"]) == (1, {"pinned": 1})
    assert find_archive(root.archive_dir, "chat.chat-1") is not None
    assert all(path.read_bytes() == raw for path, raw in pinned.items())


def test_an_unreadable_pins_file_keeps_every_conversation_but_not_workflow_tasks(root, monkeypatch, caplog):
    chat = _conversation(root, with_task=False)
    _whole_task(root)
    _pins_file(root).write_text("{not json", encoding="utf-8")
    service, _manager, _activated = _controller(
        root, monkeypatch, chat_auto_archive=True, workflow_auto_archive=True)

    with caplog.at_level(logging.WARNING):
        result = asyncio.run(service.run_once(trigger="schedule"))

    assert (result["status"], result["archived"]) == ("ok", 1)
    assert result["skipped"]["pins_unreadable"] == 1
    assert find_archive(root.archive_dir, "wf.wf-novel.task-1") is not None
    assert all(path.read_bytes() == raw for path, raw in chat.items())
    assert _pins_file(root).read_text(encoding="utf-8") == "{not json"
    assert "置顶记录无法读取" in caplog.text


# ---- fork through the latest answer ------------------------------------------

@pytest.mark.anyio
async def test_fork_through_the_latest_answer_skips_a_turn_without_one(history_web):
    env = history_web
    source = env.add()
    source.custom_title = "登录改版"
    source.record.append(entry(5, "user", "没有得到回答的一轮"))
    async with client(env.app) as http:
        response = await http.post("/api/sessions/origin/fork", json={"through_latest_answer": True})
        assert response.status_code == 200, response.text
        result = response.json()
        detail = (await http.get(f"/api/sessions/{result['session_id']}")).json()

    assert set(result) == {"success", "session_id", "reply", "source_session_id", "source_message_id",
                           "workspace_inherited"}
    assert (result["source_session_id"], result["source_message_id"]) == ("origin", "msg_00004")
    assert [message["content"] for message in detail["messages"]] == ["第一轮", "第一轮回答", "第二轮", "第二轮回答"]
    assert detail["task"] == "登录改版（分叉）"
    assert detail["source"]["title"] == "登录改版"


@pytest.mark.anyio
async def test_fork_through_the_latest_answer_needs_an_answer(history_web):
    env = history_web
    source = env.add()
    source.record = [entry(1, "user", "只有提问")]
    async with client(env.app) as http:
        assert_error(await http.post("/api/sessions/origin/fork", json={"through_latest_answer": True}),
                     409, "no_answer")


@pytest.mark.anyio
async def test_fork_through_the_latest_answer_does_not_wait_for_a_running_turn(history_web):
    env = history_web
    source = env.add()
    async with client(env.app) as http, source._invoke_lock:
        response = await asyncio.wait_for(
            http.post("/api/sessions/origin/fork", json={"through_latest_answer": True}), 2)
    assert_error(response, 409, "turn_not_finished")


@pytest.mark.anyio
async def test_fork_through_the_latest_answer_excludes_other_selectors(history_web):
    env = history_web
    env.add()
    async with client(env.app) as http:
        for body in (
            {"through_latest_answer": True, "through_message_id": "msg_00004"},
            {"through_latest_answer": True, "message_id": "msg_00003", "restore_to_draft": True},
            {"through_latest_answer": True, "user_index": 1},
            {"through_latest_answer": False},
        ):
            assert_error(await http.post("/api/sessions/origin/fork", json=body), 400, "invalid_fork_request")
