"""用不依赖厂商 SDK 的委托运行时验证 Core 宿主。"""
from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import config
from src.agent.session import AgentSession
from src.cli_agent.bridge_routes import execute_bridged_tool
from src.cli_agent.session_factory import session_runtime_info
from src.cli_agent.session_tokens import session_tokens
from src.extension_api import CliRuntimeError, SessionRuntimeHost
from src.session_runtime.errors import RuntimeUnavailableError
from src.session_runtime.host import SessionHost
from src.session_runtime.launch import launch_directory


class FakeRuntime:
    kind = "cli_fixture"

    def __init__(self, host: SessionRuntimeHost, handler):
        self.host = host
        self.handler = handler
        self.closed = asyncio.Event()

    async def run_turn(self, content: str) -> str:
        return await self.handler(self.host, content)

    async def close(self) -> None:
        self.closed.set()

    def takeover_info(self) -> None:
        return None


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def make_session(tmp_path, monkeypatch):
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr("src.agent.session_lifecycle.SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(config, "CLI_SESSIONS_DIR", tmp_path / "cli-sessions")
    monkeypatch.setattr(config, "CLI_AGENT_IDLE_UNLOAD_SECONDS", 0)

    def attach(session, handler, *, manager=None, tools=()):
        host = SessionHost(
            session, append_prompt="APPEND", workspace_path=str(tmp_path), session_manager=manager,
        )
        runtime = FakeRuntime(host, handler)
        session.attach_delegate_runtime(runtime, host=host, tools=list(tools))
        return runtime

    def make(handler, *, session_type="main", parent_id=None, manager=None, tools=()):
        session = AgentSession(
            session_type=session_type, parent_id=parent_id, agent_type="fixture",
            workspace_path=str(tmp_path), system_prompt="SYSTEM",
        )
        return session, attach(session, handler, manager=manager, tools=tools)

    return SimpleNamespace(make=make, attach=attach)


def _terminal_events(events):
    return [event for event in events if event["type"] == "stream_end"]


@pytest.mark.anyio
@pytest.mark.parametrize("stop", ["shutdown", "kill"])
async def test_dequeued_turn_waiting_for_lock_gets_one_terminal_event(make_session, monkeypatch, stop):
    from src.agent.session_manager import SessionManager

    started = asyncio.Event()
    dequeued = asyncio.Event()
    active_events, queued_events = [], []

    async def block(_host, content):
        assert content == "占用调用锁"
        started.set()
        await asyncio.Future()

    async def on_active(event):
        active_events.append(event)

    async def on_queued(event):
        queued_events.append(event)

    manager = SessionManager()
    session, runtime = make_session.make(block, session_type="sub", parent_id="parent")
    session.start_consumer()
    process = session._process_message

    async def observe_dequeue(message):
        dequeued.set()
        return await process(message)

    monkeypatch.setattr(session, "_process_message", observe_dequeue)
    active = asyncio.create_task(session.send_message("占用调用锁", event_callback=on_active))
    await asyncio.wait_for(started.wait(), 1)
    queued = asyncio.create_task(session.enqueue("等待调用锁", wait_reply=True, event_callback=on_queued))
    try:
        await asyncio.wait_for(dequeued.wait(), 1)
        assert session.inbox.empty() and session._invoke_lock.locked()
        manager.register_runtime_session(session)
        if stop == "shutdown":
            await asyncio.wait_for(manager.shutdown(), 1)
        else:
            assert (await asyncio.wait_for(manager.kill_session(session.session_id), 1))["success"]
        assert runtime.closed.is_set()
        results = await asyncio.gather(active, queued, return_exceptions=True)
        for error, events in zip(results, (active_events, queued_events)):
            assert isinstance(error, RuntimeUnavailableError)
            terminal, = _terminal_events(events)
            assert terminal["outcome"] == "failed" and terminal["error"]["code"] == error.code
    finally:
        for task in (active, queued):
            if not task.done():
                task.cancel()
        await asyncio.gather(active, queued, return_exceptions=True)
        if manager.sessions:
            await manager.shutdown()
        else:
            await session.stop_consumer()


@pytest.mark.anyio
async def test_shutdown_waits_for_core_terminal_callback_after_adapter_returns(make_session):
    ending = asyncio.Event()
    release = asyncio.Event()
    events = []

    async def complete(_host, _content):
        return "完成"

    async def on_event(event):
        if event["type"] == "stream_end":
            ending.set()
            await release.wait()
        events.append(event)

    session, runtime = make_session.make(complete)
    session.start_consumer()
    reply = asyncio.create_task(session.enqueue("已完成的轮次", wait_reply=True, event_callback=on_event))
    await asyncio.wait_for(ending.wait(), 1)
    shutdown = asyncio.create_task(session.stop_consumer())
    try:
        await asyncio.wait_for(runtime.closed.wait(), 1)
        assert not reply.done()
        release.set()
        await asyncio.wait_for(shutdown, 1)
        assert await asyncio.wait_for(reply, 1) == "完成"
        terminal, = _terminal_events(events)
        assert terminal["outcome"] == "completed"
    finally:
        release.set()
        await asyncio.gather(shutdown, reply, return_exceptions=True)


@pytest.mark.anyio
async def test_shutdown_closes_adapter_while_cancelled_turn_awaits_process_exit(make_session):
    started = asyncio.Event()
    waiting_for_exit = asyncio.Event()
    process_exited = asyncio.Event()
    events = []

    async def block(_host, _content):
        started.set()
        try:
            await asyncio.Future()
        finally:
            waiting_for_exit.set()
            await process_exited.wait()

    async def on_event(event):
        events.append(event)

    session, runtime = make_session.make(block)
    close = runtime.close

    async def close_process():
        await waiting_for_exit.wait()
        process_exited.set()
        await close()

    runtime.close = close_process
    session.start_consumer()
    reply = asyncio.create_task(session.enqueue("等待子进程", wait_reply=True, event_callback=on_event))
    await asyncio.wait_for(started.wait(), 1)
    shutdown = asyncio.create_task(session.stop_consumer())
    try:
        await asyncio.wait_for(waiting_for_exit.wait(), 1)
        await asyncio.wait_for(runtime.closed.wait(), 1)
        await asyncio.wait_for(shutdown, 1)
        with pytest.raises(RuntimeUnavailableError):
            await asyncio.wait_for(reply, 1)
        terminal, = _terminal_events(events)
        assert terminal["outcome"] == "failed" and terminal["error"]["code"] == "runtime_unavailable"
    finally:
        process_exited.set()
        await asyncio.gather(shutdown, reply, return_exceptions=True)


@pytest.mark.anyio
async def test_delegate_kill_retries_strict_save_before_broadcast(make_session, monkeypatch):
    from src.agent.session_manager import SessionManager

    async def complete(host, _content):
        host.report_connected(True)
        return "完成"

    manager = SessionManager()
    session, runtime = make_session.make(complete, session_type="sub", parent_id="parent")
    manager.register_runtime_session(session)
    token, path = _bridge_token(runtime.host)
    await session.send_message("运行")
    await session.async_save(force=True, strict=True)
    save = session.save
    events = []

    async def on_chat(event):
        events.append(event)

    def fail_save():
        raise OSError("注入写盘失败")

    monkeypatch.setattr("src.web.event_bus.event_bus.emit_chat", on_chat)
    monkeypatch.setattr("src.agent.session_lifecycle._try_emit_event", events.append)
    try:
        monkeypatch.setattr(session, "save", fail_save)
        assert not (await manager.kill_session(session.session_id))["success"]
        assert events == []
        assert session.termination_requested and runtime.closed.is_set()
        assert session_tokens.resolve(token) is None and not path.exists()
        assert not AgentSession.load(session.session_id).runtime_terminated
        with pytest.raises(RuntimeUnavailableError, match="已终止"):
            await session.send_message("不能投递")

        monkeypatch.setattr(session, "save", save)
        assert (await manager.kill_session(session.session_id))["success"]
        assert AgentSession.load(session.session_id).runtime_terminated
        assert [event["action"] for event in events if event["type"] == "session_update"] == ["killed"]
    finally:
        monkeypatch.setattr(session, "save", save)
        await manager.shutdown()


@pytest.mark.anyio
@pytest.mark.parametrize("delegated", [False, True], ids=["native", "delegate"])
async def test_quota_stream_end_and_chain_end_keep_runtime_error_codes(make_session, monkeypatch, delegated):
    from src.agent.session_manager import SessionManager
    from src.extension_api import CliQuotaExhausted

    if delegated:
        error = CliQuotaExhausted("私有额度信息", resets_at=1900000000)

        async def fail(_host, _content):
            raise error

        session, _ = make_session.make(fail)
        public_error = {
            "code": "quota_exhausted", "provider_error_code": "provider_quota_exhausted",
            "message": "模型额度或余额不足，窗口重置时间 2030-03-17T17:46:40+00:00",
            "resets_at": 1900000000,
        }
    else:
        error = RuntimeError("insufficient balance")

        class FailingGraph:
            async def astream_events(self, *_args, **_kwargs):
                raise error
                yield

        session = AgentSession(session_type="main")
        session.compiled_graph = FailingGraph()
        public_error = {"code": "provider_quota_exhausted", "message": "模型额度或余额不足"}
    events = []

    async def on_chat(event):
        events.append(event)

    monkeypatch.setattr("src.web.event_bus.event_bus.emit_chat", on_chat)
    manager = SessionManager()
    manager.register_runtime_session(session)
    try:
        with pytest.raises(type(error)):
            await session.send_message("额度失败")
        for event_type in ("stream_end", "chain_end"):
            terminal, = [event for event in events if event["type"] == event_type]
            assert terminal["outcome"] == "failed"
            assert terminal["error"] == public_error
    finally:
        await manager.shutdown()


@pytest.mark.anyio
async def test_delegated_quota_end_uses_registered_provider_copy(make_session, monkeypatch, tmp_path):
    from src.agent.session_manager import SessionManager
    from src.core import model_manager as model_manager_module
    from src.core.model_manager import ModelManager
    from src.extension_api import CliQuotaExhausted

    config_path = tmp_path / "models_config.json"
    config_path.write_text(json.dumps({"providers": {"relay": {
        "name": "Relay", "provider_type": "openai_compatible", "base_url": "https://example.com/v1",
        "models": ["fixture"], "error_messages": {"quota_exhausted": "公益模型额度已用完"},
    }}}), encoding="utf-8")
    monkeypatch.setattr(model_manager_module, "_model_manager", ModelManager(str(config_path)))

    async def fail(_host, _content):
        raise CliQuotaExhausted("私有额度信息", resets_at=1900000000)

    session, _ = make_session.make(fail)
    session.model_id = "relay:fixture"
    events = []

    async def on_chat(event):
        events.append(event)

    monkeypatch.setattr("src.web.event_bus.event_bus.emit_chat", on_chat)
    manager = SessionManager()
    manager.register_runtime_session(session)
    message = "公益模型额度已用完，窗口重置时间 2030-03-17T17:46:40+00:00"
    try:
        with pytest.raises(CliQuotaExhausted):
            await session.send_message("额度失败")
        assert session.last_error["message"] == message
        failure, = [event for event in events if event["type"] == "error"]
        assert failure["message"] == message
        for event_type in ("stream_end", "chain_end"):
            terminal, = [event for event in events if event["type"] == event_type]
            assert terminal["error"] == {
                "code": "quota_exhausted", "provider_error_code": "provider_quota_exhausted",
                "message": message, "resets_at": 1900000000,
            }
    finally:
        await manager.shutdown()


@pytest.mark.anyio
async def test_core_owns_turn_events_and_display_projection(make_session):
    args = {"text": "你好"}
    call = {"id": "tool-1", "name": "echo", "args": args}

    async def run(host, content):
        assert content == "检查 @rule:sample"
        await host.remember_provider_turn_id("provider-turn-1")
        await host.emit({"type": "token", "content": "已检查"})
        await host.append_projection({
            "type": "assistant", "content": "已检查", "reasoning_content": "先检查", "tool_calls": [call],
        })
        await host.emit({"type": "tool_start", "name": "echo", "args": args, "run_id": "tool-1"})
        await host.emit({"type": "tool_end", "name": "echo", "result": "你好", "run_id": "tool-1", "status": "completed"})
        await host.append_projection({
            "type": "tool", "content": "你好", "name": "echo", "tool_call_id": "tool-1", "tool_status": "completed",
        })
        await host.record_usage({}, quota={
            "status": "厂商原文", "resets_at": "厂商原文", "rate_limit_type": "未知窗口",
        })
        await host.record_usage({"prompt_tokens": 25, "completion_tokens": 5, "cached_tokens": 10})
        return "已检查"

    session, _ = make_session.make(run)
    attachments = [{
        "name": "样例", "resource_type": "rule", "resource_id": "sample", "reference_text": "@rule:sample",
    }]
    events = []

    async def collect(event):
        events.append(event)

    assert await session.send_message("检查 @rule:sample", event_callback=collect, attachments=attachments) == "已检查"
    assert [event["type"] for event in events] == [
        "stream_start", "token", "tool_start", "tool_end", "llm_usage", "stream_end",
    ]
    assert all(event["session_id"] == session.session_id for event in events)
    assert events[0]["baseline_record_length"] == 1
    assert events[-1]["outcome"] == "completed" and session.status == "running"
    user, assistant, tool = session.record
    assert user == {
        "id": "msg_00001", "type": "user", "content": "检查 @rule:sample",
        "attachments": attachments, "provider_turn_id": "provider-turn-1",
    }
    assert assistant["type"] == "assistant" and assistant["content"] == "已检查"
    assert assistant["reasoning_content"] == "先检查"
    assert assistant["tool_calls"] == [{
        "id": "tool-1", "type": "function", "function": {"name": "echo", "arguments": json.dumps(args, ensure_ascii=False)},
    }]
    assert (tool["type"], tool["tool_call_id"], tool["content"], tool["tool_status"]) == (
        "tool", "tool-1", "你好", "completed",
    )
    assert [message.type for message in session.lc_messages] == ["system"]
    assert events[-2]["data"] == session.token_usage
    assert session.token_usage["usage_accounting"] == "subscription"
    assert session.token_usage["api"]["total_tokens"] == 30
    assert "quota" not in session.token_usage


@pytest.mark.anyio
async def test_stream_start_carries_independent_user_message(make_session):
    async def run(host, _content):
        await host.remember_provider_turn_id("provider-turn-1")
        return "好"

    session, _ = make_session.make(run)
    events = []

    async def collect(event):
        events.append(event)

    assert await session.send_message("第一条", event_callback=collect) == "好"
    start = next(event for event in events if event["type"] == "stream_start")
    assert start["user_message"] == {"id": "msg_00001", "type": "user", "content": "第一条"}
    assert session.record[0]["provider_turn_id"] == "provider-turn-1"


@pytest.mark.anyio
@pytest.mark.parametrize("via_bridge", [False, True], ids=["event", "bridge"])
async def test_tool_start_blocks_failed_turn_retry(make_session, via_bridge):
    launched = []

    async def fail_after_start(_args):
        launched.append("work")
        raise RuntimeError("工具已执行到一半")

    async def run(host, _content):
        if via_bridge:
            result = await execute_bridged_tool(session, "work", {})
            assert result["is_error"] and launched == ["work"]
        else:
            await host.emit({"type": "tool_start", "name": "work", "run_id": "work-1", "args": {}})
        raise CliRuntimeError("委托执行失败")

    tool = SimpleNamespace(name="work", ainvoke=fail_after_start)
    session, _ = make_session.make(run, tools=[tool])
    with pytest.raises(CliRuntimeError):
        await session.send_message("启动工具")
    assert session.failed_turn["tool_started"] is True
    assert session.failed_turn["retryable"] is False
    assert session.failed_turn["retry_block_reason"] == "tool_started"
    with pytest.raises(ValueError, match="本轮已启动工具"):
        await session.retry_failed_turn(session.failed_turn["failure_id"])


@pytest.mark.anyio
async def test_sub_routes_final_text_only_when_bridge_did_not_report(make_session):
    routed = []

    async def route_message(**message):
        routed.append(message)

    async def report(_args):
        return "汇报成功"

    async def run(_host, content):
        if content == "显式汇报":
            result = await execute_bridged_tool(session, "complete_task", {})
            assert not result["is_error"]
        return content

    tool = SimpleNamespace(name="complete_task", ainvoke=report)
    session, _ = make_session.make(
        run, session_type="sub", parent_id="parent", tools=[tool],
        manager=SimpleNamespace(route_message=route_message),
    )
    assert await session.send_message("显式汇报") == "显式汇报"
    assert routed == []
    assert await session.send_message("兜底汇报") == "兜底汇报"
    assert session.status == "completed"
    assert routed == [{
        "from_session_id": session.session_id, "to_session_id": "parent",
        "content": "兜底汇报", "kind": "turn_end",
    }]


@pytest.mark.anyio
async def test_failed_turn_preserves_provider_id_across_reload_and_retry(make_session):
    async def fail_with_id(host, _content):
        await host.remember_provider_turn_id("failed-provider-turn")
        await host.append_projection({"type": "assistant", "content": "未完成"})
        raise CliRuntimeError("第一轮失败")

    session, _ = make_session.make(fail_with_id)
    await session.add_message("user", "之前的问题")
    await session.add_message("assistant", "之前的回复")
    baseline = list(session.record)

    with pytest.raises(CliRuntimeError, match="第一轮失败"):
        await session.send_message("新问题")
    assert session.record == baseline
    assert session.failed_turn["provider_turn_id"] == "failed-provider-turn"

    restored = AgentSession.load(session.session_id)
    assert restored is not None and restored.record == baseline
    assert restored.failed_turn["provider_turn_id"] == "failed-provider-turn"

    async def fail_before_id(_host, content):
        assert content == "新问题"
        # 执行器在失败收尾前已卸载，轮次元数据仍属于这个委托会话。
        restored._delegate_host = None
        raise CliRuntimeError("重试尚未收到厂商 ID")

    make_session.attach(restored, fail_before_id)
    with pytest.raises(CliRuntimeError, match="重试尚未收到厂商 ID"):
        await restored.retry_failed_turn(restored.failed_turn["failure_id"])
    assert restored.record == baseline and restored.failed_turn["attempt_count"] == 2
    assert AgentSession.load(session.session_id).failed_turn["provider_turn_id"] == "failed-provider-turn"


def _bridge_token(host):
    launch = host.bridge_launch()
    path = Path(launch["env"]["DETERMINFLOW_SESSION_TOKEN_FILE"])
    return path.read_text(encoding="utf-8"), path


@pytest.mark.anyio
async def test_start_failure_disconnect_and_close_revoke_tokens(make_session):
    tokens = []

    async def run(host, content):
        token, path = _bridge_token(host)
        tokens.append((token, path))
        assert session_tokens.resolve(token) == session.session_id
        assert not session_runtime_info(session)["connected"]
        if content == "启动失败":
            raise CliRuntimeError("启动失败")
        host.report_connected(True)
        assert session_runtime_info(session)["connected"]
        if content == "意外断开":
            host.report_connected(False)
            assert not session_runtime_info(session)["connected"]
            assert session_tokens.resolve(token) is None and not path.exists()
            raise CliRuntimeError("意外断开")
        return "已连接"

    session, runtime = make_session.make(run)
    directory = launch_directory(session.session_id)
    assert directory.is_dir() and not session_tokens.has(session.session_id)
    assert session.delegate_runtime is runtime and not session_runtime_info(session)["connected"]
    for content in ("启动失败", "意外断开"):
        with pytest.raises(CliRuntimeError, match=content):
            await session.send_message(content)
        rejected, path = tokens[-1]
        assert session_tokens.resolve(rejected) is None and not path.exists()
    assert await session.send_message("启动成功") == "已连接"
    token, path = tokens[-1]
    assert len({issued for issued, _ in tokens}) == 3
    await session.stop_consumer()
    assert runtime.closed.is_set() and not session_runtime_info(session)["connected"]
    assert session_tokens.resolve(token) is None and not path.exists()


@pytest.mark.anyio
async def test_core_unloads_an_idle_process_without_closing_an_active_turn(make_session, monkeypatch):
    monkeypatch.setattr(config, "CLI_AGENT_IDLE_UNLOAD_SECONDS", 0.02)
    entered, finish = asyncio.Event(), asyncio.Event()

    async def connect(host, _content):
        nonlocal token
        token, _ = _bridge_token(host)
        host.report_connected(True)
        return "第一轮完成"

    async def hold(_host, _content):
        entered.set()
        await finish.wait()
        return "第二轮完成"

    token = None
    session, runtime = make_session.make(connect)
    assert await session.send_message("开始") == "第一轮完成"
    await asyncio.sleep(0)
    runtime.handler = hold
    task = asyncio.create_task(session.send_message("继续"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(runtime.closed.wait(), timeout=0.04)
        assert session.invocation_active
        assert session_tokens.resolve(token) == session.session_id
    finally:
        finish.set()
        await task
    await asyncio.wait_for(runtime.closed.wait(), timeout=1)
    assert session.delegate_runtime is runtime and not session_runtime_info(session)["connected"]
    assert session_tokens.resolve(token) is None


@pytest.mark.anyio
async def test_deleting_a_cold_delegate_session_removes_its_launch_directory(make_session):
    from src.agent.session_manager import SessionManager

    session, runtime = make_session.make(None, session_type="sub", parent_id="parent")
    directory = launch_directory(session.session_id)
    runtime.host.write_private_file("append_prompt.md", "APPEND")
    restored = AgentSession.from_dict(session.to_dict())
    assert restored.delegate_runtime is None and directory.is_dir()
    manager = SessionManager()
    manager.sessions[restored.session_id] = restored

    assert (await manager.delete_session(restored.session_id))["success"]
    assert not directory.exists()


@pytest.mark.anyio
async def test_killed_delegate_revokes_bridge_and_stays_read_only(make_session):
    import httpx
    from fastapi import FastAPI
    from src.agent.session_manager import SessionManager
    from src.cli_agent.bridge_routes import router

    async def connect(host, _content):
        host.report_connected(True)
        return "完成"

    manager = SessionManager()
    session, runtime = make_session.make(connect, session_type="sub", parent_id="parent")
    manager.register_runtime_session(session)
    token, path = _bridge_token(runtime.host)
    await session.send_message("运行")
    app = FastAPI()
    app.state.session_manager = manager
    app.include_router(router)

    def headers(value):
        return {"Authorization": f"Bearer {value}"}

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 1234)), base_url="http://test",
        ) as client:
            assert (await client.get("/api/cli-bridge/tools", headers=headers(token))).status_code == 200
            assert (await manager.kill_session(session.session_id))["success"]
            assert runtime.closed.is_set() and not path.exists()
            assert (await client.get("/api/cli-bridge/tools", headers=headers(token))).status_code == 401
            # 独立验证桥路由的终止门禁，即使令牌登记异常仍拒绝。
            residual = session_tokens.issue(session.session_id)
            rejected = await client.get("/api/cli-bridge/tools", headers=headers(residual))
            assert rejected.status_code == 403 and "已终止" in rejected.json()["detail"]["message"]
        restored = AgentSession.load(session.session_id)
        info = session_runtime_info(restored)
        assert not info["available"] and "已终止" in info["unavailable_reason"]
    finally:
        session_tokens.revoke(session.session_id)
        await manager.shutdown()


def test_core_never_imports_claude_agent_sdk():
    src = Path(__file__).resolve().parents[1] / "src"
    forbidden = []
    for path in sorted(src.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            else:
                continue
            if any(module.split(".", 1)[0] == "claude_agent_sdk" for module in modules):
                forbidden.append(f"{path.relative_to(src)}:{node.lineno}")
    assert not forbidden, forbidden
