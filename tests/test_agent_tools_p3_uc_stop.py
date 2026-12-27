"""stop_session 的 turn_state、等锁消息作废，以及整轮撤回后的留存。"""
from __future__ import annotations

import asyncio

import pytest

from src.agent.session import AgentSession
from src.agent.session_held import parse_held_messages, strip_agent_header
from tests._agent_tools_p3_uc_support import AIMessage, eventually, step_tool, uc_env

pytestmark = pytest.mark.storage
BACKENDS = pytest.mark.parametrize("backend", ["off", "sqlite"])


def run(scenario):
    asyncio.run(asyncio.wait_for(scenario(), 60))


def _pair(env, model, tools=()):
    """父会话和一个已就绪的子代理。"""
    manager = env.manager()
    env.session(manager, "parent01", custom_title="总控")
    sub = env.session(
        manager, "sub00001", session_type="sub", parent_id="parent01", agent_type="subagent",
        model=model, tools=tools, start=True, status="completed",
    )
    return manager, sub


def test_held_messages_round_trip_and_old_files():
    session = AgentSession(session_id="held0001", session_type="main")
    assert "held_messages" not in session.to_dict()
    assert AgentSession.from_dict(session.to_dict()).held_messages == []
    entry = {
        "content": "正文", "kind": "task", "seq": None, "created_at": "2026-12-25T00:00:00+00:00",
        "agent_source": {"session_id": "p", "relation": "父会话", "title": "t", "kind": "task"},
        "reason": "interrupted_by_restart",
    }
    session.held_messages = [entry]
    assert AgentSession.from_dict(session.to_dict()).held_messages == [entry]
    assert parse_held_messages([entry, "x", {**entry, "kind": "other"}, {**entry, "reason": "?"}, {}]) == [entry]
    assert parse_held_messages(None) == []


def test_strip_agent_header_only_removes_route_header():
    assert strip_agent_header("[来自父会话「a]b」(p) 的消息 · 非用户输入]\n\n第一段\n\n第二段") == "第一段\n\n第二段"
    assert strip_agent_header("[来自别处] 正文") == "[来自别处] 正文"


@BACKENDS
def test_stop_before_any_output_rolls_back_and_holds_agent_message(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            model = env.gated()
            manager, sub = _pair(env, model)
            assert (await manager.route_message("parent01", "sub00001", "改一下接口"))["success"]
            await asyncio.wait_for(model.control.entered.wait(), 5)
            result = await manager.stop_session("sub00001", caller_session_id="parent01")
            assert result["success"] and result["turn_state"] == "rolled_back"
            assert result["cleared_inbox_count"] == 0
            assert [item for item in sub.record if item.get("type") == "user"] == []
            [held] = sub.held_messages
            assert set(held) == {"content", "agent_source", "kind", "seq", "created_at", "reason"}
            assert held["content"] == "改一下接口" and held["kind"] == "message"
            assert held["reason"] == "turn_rolled_back" and held["seq"] is None
            assert held["agent_source"] == {
                "session_id": "parent01", "relation": "父会话", "title": "总控", "kind": "message",
            }
            await sub.async_save(force=True)
            assert AgentSession.load("sub00001").held_messages == [held]
            # 再停一次时没有在跑的轮次，也不会重复留存。
            again = await manager.stop_session("sub00001", caller_session_id="parent01")
            assert again["turn_state"] == "idle" and len(sub.held_messages) == 1
    run(scenario)


@BACKENDS
def test_stop_after_a_tool_step_keeps_the_turn(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            model = env.gated(AIMessage(content="", tool_calls=[{"id": "c1", "name": "step", "args": {}}]))
            manager, sub = _pair(env, model, [step_tool()])
            await manager.route_message("parent01", "sub00001", "先走一步")
            await asyncio.wait_for(model.control.entered.wait(), 5)
            result = await manager.stop_session("sub00001", caller_session_id="parent01")
            assert result["turn_state"] == "kept", result
            assert sub.held_messages == []
            assert any(item.get("type") == "tool" for item in sub.record)
    run(scenario)


def test_stop_reports_idle_for_cold_sessions(monkeypatch, tmp_path):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "off") as env:
            manager = env.manager()
            env.session(manager, "parent01")
            sub = AgentSession(session_id="sub00001", session_type="sub", parent_id="parent01")
            sub.save()
            manager._session_catalog.upsert_session(sub)
            result = await manager.stop_session("sub00001", caller_session_id="parent01")
            assert result["success"] and result["turn_state"] == "idle"
    run(scenario)


@BACKENDS
def test_message_waiting_for_the_lock_is_cleared(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            manager, sub = _pair(env, env.model)
            await sub._invoke_lock.acquire()
            try:
                await manager.route_message("parent01", "sub00001", "等锁的一条")
                await eventually(lambda: sub._inbox_waiting_message is not None)
                await manager.route_message("parent01", "sub00001", "队列里的一条")
                result = await manager.stop_session("sub00001", caller_session_id="parent01")
            finally:
                sub._invoke_lock.release()
            assert result["cleared_inbox_count"] == 2 and result["turn_state"] == "idle"
            # 停止之后的新消息照常处理，被清掉的两条都不会执行。
            await manager.route_message("parent01", "sub00001", "新的一条")
            await eventually(lambda: env.model.received_messages and not sub.invocation_active and sub.inbox.empty())
            users = [item["content"] for item in sub.record if item.get("type") == "user"]
            assert len(users) == 1 and users[0].endswith("新的一条")
            assert len(env.model.received_messages) == 1
            assert sub.held_messages == []
    run(scenario)


@BACKENDS
def test_user_input_is_never_held(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            model = env.gated()
            manager, sub = _pair(env, model)
            turn = asyncio.create_task(sub.send_message("用户自己说的"))
            await asyncio.wait_for(model.control.entered.wait(), 5)
            result = await manager.stop_session("sub00001", caller_session_id="parent01")
            await turn
            assert result["turn_state"] == "rolled_back" and sub.held_messages == []
    run(scenario)


@BACKENDS
def test_first_task_is_held_with_task_kind(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            manager = env.manager()
            env.session(manager, "parent01", custom_title="总控")
            env.model = model = env.gated()
            created = await manager.create_sub_session("整理接口", parent_id="parent01")
            assert created["success"], created
            sub = manager.sessions[created["session_id"]]
            await asyncio.wait_for(model.control.entered.wait(), 5)
            result = await manager.stop_session(sub.session_id, caller_session_id="parent01")
            assert result["turn_state"] == "rolled_back"
            [held] = sub.held_messages
            assert (held["content"], held["kind"], held["reason"]) == ("整理接口", "task", "turn_rolled_back")
            assert held["agent_source"] == {
                "session_id": "parent01", "relation": "父会话", "title": "总控", "kind": "task",
            }
            assert sub._first_task_input is None
    run(scenario)


@BACKENDS
def test_interface_stop_of_origin_message_is_held(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            manager = env.manager()
            env.session(manager, "origin01")
            model = env.gated()
            started = env.session(manager, "started1", origin_session_id="origin01", model=model, start=True)
            await manager.route_message("origin01", "started1", "发起方的要求")
            await asyncio.wait_for(model.control.entered.wait(), 5)
            await started.abort()
            await eventually(lambda: not started.invocation_active)
            assert [(item["content"], item["agent_source"]["relation"]) for item in started.held_messages] == [
                ("发起方的要求", "发起方"),
            ]
            assert started.status == "running"
    run(scenario)


@BACKENDS
def test_stop_before_the_model_call_is_held(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            manager, sub = _pair(env, env.model)
            preparing, release = asyncio.Event(), asyncio.Event()

            async def slow_compress(*_args, **_kwargs):
                preparing.set()
                await release.wait()

            sub._check_and_compress_messages = slow_compress
            await manager.route_message("parent01", "sub00001", "准备阶段")
            await asyncio.wait_for(preparing.wait(), 5)
            stopping = asyncio.create_task(manager.stop_session("sub00001", caller_session_id="parent01"))
            await eventually(lambda: sub._abort_requested)
            release.set()
            result = await stopping
            assert result["turn_state"] == "rolled_back"
            assert [item["content"] for item in sub.held_messages] == ["准备阶段"]
            assert env.model.received_messages == []
    run(scenario)


def test_cancelled_task_holds_input_before_restoring(monkeypatch, tmp_path):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "off") as env:
            model = env.gated()
            manager, sub = _pair(env, model)
            await manager.route_message("parent01", "sub00001", "被取消的一轮")
            await asyncio.wait_for(model.control.entered.wait(), 5)
            sub._invocation_task.cancel()
            await eventually(lambda: not sub.invocation_active)
            assert sub.record == []
            assert [(item["content"], item["reason"]) for item in sub.held_messages] == [
                ("被取消的一轮", "turn_rolled_back"),
            ]
            assert (sub.last_error or {}).get("code") != "interrupted_by_restart"
    run(scenario)


def test_terminated_session_holds_nothing(monkeypatch, tmp_path):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "off") as env:
            model = env.gated()
            manager, sub = _pair(env, model)
            await manager.route_message("parent01", "sub00001", "会话要被终止")
            await asyncio.wait_for(model.control.entered.wait(), 5)
            assert (await manager.kill_session("sub00001"))["success"]
            assert sub.held_messages == []
    run(scenario)
