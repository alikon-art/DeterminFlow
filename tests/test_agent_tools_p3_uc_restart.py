"""重启扫描与冷子代理续接。"""
from __future__ import annotations

import asyncio
import json

import pytest

from src.agent import session_manager as session_manager_module
from src.agent.session import AgentSession
from src.session_runtime.host import SessionHost
from tests._agent_tools_p3_uc_support import eventually, uc_env
from tests.test_agent_tools_session_layer import FakeCliAdapter
from tests.test_agent_tools_p3_uc_stop import BACKENDS, run

pytestmark = pytest.mark.storage


def _file(env, session_id) -> dict:
    return json.loads((env.tmp_path / "sessions" / f"{session_id}.json").read_text(encoding="utf-8"))


def _write(session_id, status="completed", **fields) -> AgentSession:
    names = ("session_type", "parent_id", "agent_type", "task_description", "runtime_scope", "workflow_id")
    session = AgentSession(session_id=session_id, **{key: fields.pop(key) for key in names if key in fields})
    session.model_id = "glm:glm-5"
    session.status = status
    for key, value in fields.items():
        setattr(session, key, value)
    session.save()
    return session


def _write_tree(status="completed", **fields):
    _write("parent01", "running", session_type="main", agent_type="main")
    return _write(
        "sub00001", status, session_type="sub", parent_id="parent01", agent_type="subagent",
        **{"task_description": "整理接口", "record": [
            {"id": "msg_00001", "type": "user", "content": "整理接口"},
            {"id": "msg_00002", "type": "assistant", "content": "做了一半"},
        ], **fields},
    )


async def _idle(session):
    await eventually(lambda: session.inbox.empty() and not session.invocation_active and session.status == "completed")


@BACKENDS
def test_shutdown_restart_and_continue(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            manager = env.manager()
            env.session(manager, "parent01", custom_title="总控")
            env.model = model = env.gated()
            created = await manager.create_sub_session("整理接口", parent_id="parent01", title="接口")
            sub_id = created["session_id"]
            old_tools = sorted(tool.name for tool in manager.sessions[sub_id].tools)
            prompt = manager.sessions[sub_id].system_prompt
            await asyncio.wait_for(model.control.entered.wait(), 5)
            await manager.shutdown()
            assert _file(env, sub_id)["status"] == "streaming"

            env.model = type(env.model).__mro__[1](responses=env.model.responses)
            env.created.clear()
            manager = env.restart()
            saved = _file(env, sub_id)
            assert saved["status"] == "error" and saved["last_error"]["code"] == "interrupted_by_restart"
            parent = manager.sessions["parent01"]
            [notice] = parent.held_messages
            assert notice["kind"] == "failure" and notice["reason"] == "interrupted_by_restart"
            assert notice["content"] == "在上次运行中被重启打断，任务未完成；可用 send_message 续接"
            assert notice["agent_source"] == {
                "session_id": sub_id, "relation": "子代理", "title": "接口", "kind": "failure",
            }
            assert _file(env, "parent01")["held_messages"] == [notice]
            assert env.created == [] and env.model.received_messages == []

            manager = env.restart()
            assert len(manager.sessions["parent01"].held_messages) == 1

            result = await manager.route_message("parent01", sub_id, "接着做")
            assert result["success"], result
            sub = manager.sessions[sub_id]
            assert env.created[0]["model_override"] == "glm:glm-5"
            assert sorted(tool.name for tool in sub.tools) == old_tools and old_tools
            assert sub.system_prompt == prompt
            await _idle(sub)
            assert len(env.model.received_messages) == 1
            assert sub.get_last_assistant_message() == "完成"
            users = [item["content"] for item in sub.record if item.get("type") == "user"]
            if backend == "off":
                # 首轮已从历史撤回，留存的原任务作为独立消息跟着续接消息送达一次。
                sent = [str(item.content) for item in env.model.received_messages[0] if item.type == "human"]
                assert sent == [
                    "[来自父会话「总控」(parent01) 的消息 · 非用户输入]\n\n接着做",
                    "[来自父会话「总控」(parent01) 的原始任务 · 非用户输入]\n\n整理接口",
                ]
                assert users == sent and sub.held_messages == []
                assert "held_messages" not in _file(env, sub_id)
            else:
                assert users[-1].endswith("接着做")
                assert users[0] == "整理接口" and len(users) == 2 and sub.held_messages == []
    run(scenario)


def test_interface_stop_before_shutdown_is_not_an_interrupt(monkeypatch, tmp_path):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "off") as env:
            manager = env.manager()
            env.session(manager, "parent01")
            env.model = model = env.gated()
            sub_id = (await manager.create_sub_session("整理接口", parent_id="parent01"))["session_id"]
            await asyncio.wait_for(model.control.entered.wait(), 5)
            await manager.stop_session(sub_id, caller_session_id="parent01")
            await manager.shutdown()
            assert _file(env, sub_id)["status"] == "completed"
            manager = env.restart()
            assert manager.sessions["parent01"].held_messages == []
            assert "last_error" not in _file(env, sub_id)
    run(scenario)


@BACKENDS
def test_shutdown_interrupts_origin_turn(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            manager = env.manager()
            env.session(manager, "origin01")
            model = env.gated()
            env.session(manager, "started1", origin_session_id="origin01", model=model, start=True)
            await manager.route_message("origin01", "started1", "发起方的要求")
            await asyncio.wait_for(model.control.entered.wait(), 5)
            await manager.shutdown()
            manager = env.restart()
            [notice] = manager.sessions["origin01"].held_messages
            assert notice["agent_source"]["session_id"] == "started1"
            assert notice["agent_source"]["relation"] == "你发起的会话"
            assert _file(env, "started1")["last_error"]["code"] == "interrupted_by_restart"
            assert manager.sessions["started1"].held_messages == [] or backend == "off"
    run(scenario)


def test_scan_after_a_crash_picks_only_interrupted_sessions(monkeypatch, tmp_path):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "off") as env:
            _write_tree("streaming")
            _write("sub00002", "completed", session_type="sub", parent_id="parent01")
            _write("sub00003", "streaming", session_type="sub", parent_id="parent01",
                   runtime_scope="workflow", workflow_id="wf")
            _write("sub00004", "running", session_type="sub", parent_id="parent01", task_description="还没开始")
            _write("started1", "streaming", session_type="main", origin_session_id="parent01", record=[
                {"id": "msg_00001", "type": "user", "content": "x", "source": "agent:parent01"}])
            _write("started2", "streaming", session_type="main", origin_session_id="parent01", record=[
                {"id": "msg_00001", "type": "user", "content": "x", "source": "agent:parent01"},
                {"id": "msg_00002", "type": "assistant", "content": "y"},
                {"id": "msg_00003", "type": "user", "content": "用户后来说的"}])
            manager = env.restart()
            held = manager.sessions["parent01"].held_messages
            assert {item["agent_source"]["session_id"] for item in held} == {"sub00001", "sub00004", "started1"}
            assert len(held) == 3
            assert _file(env, "sub00003")["status"] == "streaming"
            assert [(item["content"], item["kind"]) for item in _file(env, "sub00004")["held_messages"]] == [
                ("还没开始", "task"),
            ]
            assert "held_messages" not in _file(env, "sub00001")
            assert env.created == []
    run(scenario)


def test_scan_does_not_run_for_the_workflow_process(monkeypatch, tmp_path):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "off") as env:
            _write_tree("streaming")
            manager = env.manager()
            manager.load_sessions(hot_runtime_scope="catalog")
            assert _file(env, "sub00001")["status"] == "streaming"
    run(scenario)


@BACKENDS
def test_concurrent_messages_load_a_finished_sub_once(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            _write_tree("completed", held_messages=[])
            manager = env.restart()
            assert manager.get_session("sub00001").compiled_graph is None  # 冷缓存里已有对象
            results = await asyncio.gather(*(
                manager.route_message("parent01", "sub00001", text) for text in ("甲", "乙")
            ))
            assert all(item["success"] for item in results), results
            sub = manager.sessions["sub00001"]
            await asyncio.wait_for(sub.inbox.join(), 10)
            await _idle(sub)
            # 合成一轮还是分两轮取决于到达时机；两条都要送达，且各只有一份。
            sent = [str(item.content) for item in env.model.received_messages[-1] if item.type == "human"]
            assert [sum(text.endswith(f"\n\n{body}") for text in sent) for body in ("甲", "乙")] == [1, 1]
            assert len(env.created) == 1
            assert "sub00001" not in manager._cold_session_lru
            contents = [str(message.content) for message in env.model.received_messages[0]]
            assert "做了一半" in contents
    run(scenario)


def test_cold_load_counts_toward_the_limit(monkeypatch, tmp_path):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "off") as env:
            _write_tree()
            manager = env.restart()
            monkeypatch.setattr(session_manager_module, "MAX_SUB_SESSIONS", 1)
            busy = env.session(manager, "busy0001", session_type="sub", parent_id="parent01")
            busy.status = "running"
            result = await manager.route_message("parent01", "sub00001", "接着做")
            assert result == {"success": False, "message": "已达到最大并发 sub session 数量 (1)"}
            assert manager.get_session("sub00001").compiled_graph is None and env.created == []
            busy.status = "completed"
            assert (await manager.route_message("parent01", "sub00001", "接着做"))["success"]
            assert manager.get_active_sub_count() == 1
            await _idle(manager.sessions["sub00001"])
    run(scenario)


@pytest.mark.parametrize("model", ["gone:model-x", "model-x"])
def test_unavailable_model_is_reported_without_fallback(monkeypatch, tmp_path, model):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "off") as env:
            _write_tree(model_id=model)
            manager = env.restart()
            result = await manager.route_message("parent01", "sub00001", "接着做")
            assert result == {
                "success": False, "code": "model_unavailable",
                "message": f"该子代理保存的模型 {model} 已不可用；可以新派一个，并用 get_session 读它已有的结果",
            }
            assert env.created == [] and manager.get_active_sub_count() == 0
    run(scenario)


def test_missing_and_unreachable_targets(monkeypatch, tmp_path):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "off") as env:
            _write_tree()
            _write("other001", "running", session_type="main")
            manager = env.restart()
            for main in ("parent01", "other001"):
                manager.sessions[main].setup_graph(env.model, [])
            missing = await manager.route_message("parent01", "nothere1", "在吗")
            assert missing["code"] == "session_not_found"
            crossed = await manager.route_message("other001", "sub00001", "在吗")
            assert not crossed["success"] and "跨委派会话树" in crossed["message"]
            assert env.created == []
    run(scenario)


def test_failed_rebuild_leaves_the_session_cold(monkeypatch, tmp_path):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "off") as env:
            _write_tree()
            manager = env.restart()

            def broken(**_kwargs):
                raise RuntimeError("secret detail")

            monkeypatch.setattr("src.core.llm_client.create_llm", broken)
            result = await manager.route_message("parent01", "sub00001", "接着做")
            assert result["code"] == "runtime_unavailable" and "secret" not in result["message"]
            sub = manager.get_session("sub00001")
            assert sub.compiled_graph is None and "sub00001" in manager._cold_session_lru
            assert sub.status == "completed" and sub._consumer_task is None
    run(scenario)


def _attach_cli(env, manager, session, run_turn):
    async def fake_run(_adapter, content):
        return await run_turn(content)

    host = SessionHost(
        session, append_prompt="", workspace_path=str(env.tmp_path), session_manager=manager, interruptible=True,
    )
    host.check_available = lambda: None
    host.check_provider = lambda: None
    session.runtime_kind = "cli_claude"
    session.attach_delegate_runtime(FakeCliAdapter(run_fn=fake_run), host=host, tools=[], kind="cli_claude")
    manager.register_runtime_session(session)


def test_cli_sub_interrupted_by_shutdown_is_reported_as_not_resumable(monkeypatch, tmp_path):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "off") as env:
            manager = env.manager()
            env.session(manager, "parent01")
            sub = AgentSession(session_id="clisub01", session_type="sub", parent_id="parent01")
            entered = asyncio.Event()

            async def run_turn(_content):
                entered.set()
                await asyncio.Event().wait()

            _attach_cli(env, manager, sub, run_turn)
            turn = asyncio.create_task(sub.send_message("CLI 任务"))
            await asyncio.wait_for(entered.wait(), 5)
            await manager.shutdown()
            await asyncio.gather(turn, return_exceptions=True)
            assert _file(env, "clisub01")["status"] == "streaming"
            manager = env.restart()
            [notice] = manager.sessions["parent01"].held_messages
            assert notice["content"] == "在上次运行中被重启打断，任务未完成；该会话不能续接，可另派"
            assert _file(env, "clisub01")["last_error"]["code"] == "interrupted_by_restart"
            refused = await manager.route_message("parent01", "clisub01", "继续")
            assert refused["code"] == "runtime_unavailable" and "Graph" not in refused["message"]
    run(scenario)


def test_stopped_cli_turn_is_kept(monkeypatch, tmp_path):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "off") as env:
            manager = env.manager()
            env.session(manager, "parent01")
            sub = AgentSession(session_id="clisub01", session_type="sub", parent_id="parent01")
            entered = asyncio.Event()

            async def run_turn(_content):
                entered.set()
                await sub._abort_event.wait()
                return ""

            _attach_cli(env, manager, sub, run_turn)
            turn = asyncio.create_task(sub.send_message("CLI 任务"))
            await asyncio.wait_for(entered.wait(), 5)
            result = await manager.stop_session("clisub01", caller_session_id="parent01")
            await turn
            assert result["turn_state"] == "kept" and sub.held_messages == []
    run(scenario)
