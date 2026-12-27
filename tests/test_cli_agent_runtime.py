"""用登记的内存委托运行时验证 Core 会话执行边界。"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import config
from src.agent.session import AgentSession
from src.cli_agent.session_factory import attach_session_runtime, session_runtime_info
from src.cli_agent.session_tokens import session_tokens
from src.core.approval_manager import ApprovalManager
from src.extension_api import CliProviderError, CliRuntimeError, TERMINAL_TAKEOVER, TURN_INTERRUPT
from src.session_runtime.launch import (
    issue_bridge_launch,
    launch_directory,
    prepare_launch_directory,
    revoke_bridge_launch,
)
from tests.session_runtime_fixture import LocalAdapter, fixture_registry

pytestmark = pytest.mark.anyio
MODEL_ID = "fixture:fixture-model"


@pytest.fixture
def anyio_backend():
    return "asyncio"


class FixtureAdapter(LocalAdapter):
    def __init__(self, host, startup):
        super().__init__(host, startup)
        self.external_id = startup.external_session_id
        self.connections = []
        self.bridge = None
        self.run = None
        self.interrupted = asyncio.Event()

    async def run_turn(self, content):
        if self.bridge is None:
            self.connections.append(self.external_id)
            self.bridge = self.host.bridge_launch()
            if self.external_id is None:
                self.external_id = "external-new"
                await self.host.remember_external_session_id(self.external_id)
            self.host.report_connected(True)
        if self.run is not None:
            return await self.run(self.host, content)
        await self.host.append_projection({"type": "assistant", "content": "完成"})
        return "完成"

    async def close(self):
        self.bridge = None
        await super().close()

    async def interrupt(self):
        self.interrupted.set()


@pytest.fixture
def make_runtime(tmp_path, monkeypatch):
    sessions = tmp_path / "sessions"
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", sessions)
    monkeypatch.setattr(config, "CLI_SESSIONS_DIR", tmp_path / "cli-sessions")
    monkeypatch.setattr(config, "CLI_AGENT_IDLE_UNLOAD_SECONDS", 0)
    monkeypatch.setattr(config, "CLI_AGENT_SESSIONS_ENABLED", True)
    binary = tmp_path / "fixture-cli"
    binary.touch(mode=0o700)
    provider = {"provider_type": "cli_agent", "cli": "fixture", "models": ["fixture-model"], "cli_path": str(binary)}
    monkeypatch.setattr("src.core.model_manager.get_model_manager",
                        lambda: SimpleNamespace(get_provider=lambda key: provider if key == "fixture" else None))
    registry = fixture_registry(
        adapter=FixtureAdapter,
        capabilities={TERMINAL_TAKEOVER, TURN_INTERRUPT},
        takeover=lambda external_id, cwd, _provider: {"external_id": external_id, "cwd": cwd},
    )

    async def make(*, session_type="main", parent_id=None, **services):
        session = AgentSession(
            session_type=session_type, parent_id=parent_id, agent_type="main",
            workspace_path=str(tmp_path), system_prompt="AGENT PROMPT",
        )
        manager = SimpleNamespace(
            _extension_manager=SimpleNamespace(session_runtime_registry=registry), **services,
        )
        runtime = await attach_session_runtime(
            manager, session, agent_def=SimpleNamespace(description="BRIEF", max_turns=7),
            runtime_kind="cli_fixture", model_id=MODEL_ID, model_params={"reasoning_effort": "high"}, tools=[],
        )
        return session, runtime, registry

    return make


def collector(events):
    async def callback(event):
        events.append(dict(event))
    return callback


async def test_launch_writes_private_files_and_task_brief(make_runtime):
    session, runtime, registry = await make_runtime()
    directory = launch_directory(session.session_id)
    prompt = runtime.host.system_prompt()
    assert prompt["mode"] == "append" and prompt["text"].endswith("AGENT PROMPT")
    append_path = Path(runtime.host.write_private_file("append_prompt.md", prompt["text"]))
    assert append_path == directory / "append_prompt.md"
    assert (append_path.stat().st_mode & 0o777) == 0o600
    assert session_runtime_info(session, registry=registry)["takeover"] is None
    assert not (directory / "session_token").exists()

    try:
        assert await session.send_message("检查启动配置") == "完成"
        bridge = runtime.bridge
        assert bridge["name"] == "determinflow" and bridge["command"] == sys.executable
        assert bridge["args"][-1].endswith("bridge_server.py")
        assert bridge["env"]["DETERMINFLOW_BRIDGE_URL"].endswith("/api/cli-bridge")
        token_path = Path(bridge["env"]["DETERMINFLOW_SESSION_TOKEN_FILE"])
        assert token_path == directory / "session_token"
        assert (token_path.stat().st_mode & 0o777) == 0o600
        assert "token" not in " ".join(bridge["args"])
        assert session.runtime_kind == "cli_fixture" and session.compiled_graph is runtime
    finally:
        await session.stop_consumer()

    brief = Path(session.workspace_path) / ".determinflow" / "TASK.md"
    assert brief.read_text(encoding="utf-8") == (
        "# DeterminFlow 任务简报\n\n"
        f"- 会话：{session.session_id}\n"
        "- 身份：Main\n"
        f"- Agent：{session.agent_type}（BRIEF）\n"
        f"- 工作目录：{session.workspace_path}\n\n"
        "## 任务\n\n"
        "（由对话消息给出）\n\n"
        "与 DeterminFlow 的交互只通过 `determinflow` MCP 下的工具；委派统一调用 create_sub_session。\n"
    )


@pytest.mark.parametrize("frozen", [False, True])
def test_bridge_command_follows_the_way_the_backend_was_started(tmp_path, monkeypatch, frozen):
    monkeypatch.setattr(config, "CLI_SESSIONS_DIR", tmp_path / "cli-sessions")
    monkeypatch.setattr(config, "CLI_BRIDGE_BASE_URL", "")
    monkeypatch.setattr(sys, "executable", "/opt/backend/program")
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    directory = prepare_launch_directory("session")
    bridge = issue_bridge_launch("session", directory)
    revoke_bridge_launch("session", directory)

    script = Path(config.__file__).parent / "cli_agent" / "bridge_server.py"
    assert bridge["command"] == "/opt/backend/program"
    assert bridge["args"] == (["--cli-tool-bridge"] if frozen else ["-I", str(script)])
    assert bridge["env"] == {
        "DETERMINFLOW_BRIDGE_URL": f"http://127.0.0.1:{config.WEB_PORT}/api/cli-bridge",
        "DETERMINFLOW_SESSION_TOKEN_FILE": str(directory / "session_token"),
    }


async def test_turn_streams_events_and_projects_record(make_runtime):
    session, runtime, _ = await make_runtime()
    events = []
    args = {"session_id": "parent", "content": "进度"}
    tool = {"id": "tool-1", "name": "send_message", "args": args}

    async def run(host, _content):
        await host.emit({"type": "reasoning_token", "content": "先想想"})
        await host.emit({"type": "tool_call_delta", "run_id": tool["id"], "name": tool["name"], "args": args})
        await host.emit({"type": "tool_start", "run_id": tool["id"], "name": tool["name"], "args": args})
        await host.append_projection({
            "type": "assistant", "content": "", "reasoning_content": "先想想", "tool_calls": [tool],
        })
        await host.emit({"type": "tool_end", "run_id": tool["id"], "name": tool["name"], "status": "completed"})
        await host.append_projection({
            "type": "tool", "content": "已报告", "name": tool["name"], "tool_call_id": tool["id"],
            "tool_status": "completed",
        })
        await host.record_usage({"prompt_tokens": 100})
        await host.emit({"type": "token", "content": "完成"})
        await host.append_projection({"type": "assistant", "content": "完成"})
        await host.record_usage({"prompt_tokens": 200})
        return "完成"

    runtime.run = run
    try:
        assert await session.send_message("你好，世界", event_callback=collector(events)) == "完成"
    finally:
        await session.stop_consumer()

    assert [event["type"] for event in events] == [
        "stream_start", "reasoning_token", "tool_call_delta", "tool_start", "tool_end",
        "llm_usage", "token", "llm_usage", "stream_end",
    ]
    assert events[-1]["outcome"] == "completed"
    assert events[3]["name"] == "send_message" and events[3]["run_id"] == tool["id"]
    assert events[3]["args"] == args
    assert events[4]["status"] == "completed" and events[4]["run_id"] == tool["id"]
    assert [entry["type"] for entry in session.record] == ["user", "assistant", "tool", "assistant"]
    assert session.record[1]["reasoning_content"] == "先想想"
    assert session.record[1]["tool_calls"][0]["function"]["name"] == "send_message"
    assert session.record[2]["tool_call_id"] == tool["id"]
    assert session.record[3]["content"] == "完成"
    assert [message.type for message in session.lc_messages] == ["system"]
    assert session.token_usage["usage_accounting"] == "subscription"
    assert session.token_usage["api"]["prompt_tokens"] == 200 and session.token_usage["llm_call_count"] == 2
    assert session.status == "running" and session.failed_turn is None
    assert session.external_session_id == "external-new"


async def test_cold_unload_resumes_with_external_session_id(make_runtime):
    session, runtime, _ = await make_runtime()
    try:
        await session.send_message("第一轮")
        first_id = session.external_session_id
        assert session.delegate_connected
        await session.stop_consumer()
        assert not session.delegate_connected and not session_tokens.has(session.session_id)
        await session.send_message("第二轮")
    finally:
        await session.stop_consumer()
    assert runtime.connections == [None, first_id]
    assert session.external_session_id == first_id
    assert [entry["type"] for entry in session.record].count("user") == 2


async def test_idle_disconnect_revokes_bridge_token(make_runtime):
    session, runtime, _ = await make_runtime()
    try:
        assert await session.send_message("完成一轮后保持空闲") == "完成"
        assert session.delegate_connected
        token_path = launch_directory(session.session_id) / "session_token"
        token = token_path.read_text(encoding="utf-8")
        assert session_tokens.resolve(token) == session.session_id
        await runtime.close()
        assert not session.delegate_connected
        assert session_tokens.resolve(token) is None and not token_path.exists()
        external_id = session.external_session_id
        assert await session.send_message("断开后的第一条消息") == "完成"
        assert session.delegate_connected
        assert runtime.connections == [None, external_id]
    finally:
        await session.stop_consumer()


@pytest.mark.parametrize("with_window", [False, True], ids=["status-only", "warning-in-same-window"])
async def test_rate_limit_changes_record_quota_with_successful_turn(make_runtime, with_window):
    session, runtime, _ = await make_runtime()
    events = []
    quota = {"status": "allowed"}
    if with_window:
        quota.update(resets_at=1900000000, rate_limit_type="five_hour")
    latest = {**quota, "status": "allowed_warning"} if with_window else quota

    async def run(host, _content):
        await host.record_usage({}, quota=quota)
        if with_window:
            await host.record_usage({}, quota=latest)
        await host.record_usage({"prompt_tokens": 1})
        await host.record_usage({"prompt_tokens": 2})
        return "完成"

    runtime.run = run
    try:
        assert await session.send_message("正常完成", event_callback=collector(events)) == "完成"
        await session.async_save(force=True, strict=True)
    finally:
        await session.stop_consumer()

    reported = [event["data"] for event in events if event["type"] == "llm_usage"]
    assert reported[0]["quota"] == quota
    if with_window:
        assert reported[1]["quota"] == latest
    assert reported[-1]["quota"] == latest
    restored = AgentSession.load(session.session_id)
    assert restored.token_usage["quota"] == latest
    assert restored.token_usage["llm_call_count"] == 2
    assert restored.get_cumulative_token_usage()[session.model_id]["call_count"] == 2


async def test_abort_interrupts_cli_and_marks_turn_cancelled(make_runtime):
    session, runtime, _ = await make_runtime()
    events = []
    started = asyncio.Event()

    async def run(host, _content):
        await host.emit({"type": "token", "content": "进行中"})
        started.set()
        await runtime.interrupted.wait()
        assert host.abort_requested()
        return "已被打断"

    runtime.run = run
    task = asyncio.create_task(session.send_message("慢慢说", event_callback=collector(events)))
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        await session.abort()
        assert await asyncio.wait_for(task, timeout=1) == "已被打断"
        assert events[-1]["type"] == "stream_end" and events[-1]["outcome"] == "cancelled"
        assert runtime.interrupted.is_set()
    finally:
        await session.stop_consumer()


async def test_permission_request_maps_to_approval_card(make_runtime, monkeypatch):
    approval = ApprovalManager()
    pending = asyncio.Event()
    monkeypatch.setattr(approval, "_emit_approval_event", lambda _request: pending.set())

    async def run(host, _content):
        result = await host.request_approval("execute_command", "ls -la")
        return result["status"]

    for decision, expected in (("approve", "approved"), ("reject", "rejected")):
        pending.clear()
        session, runtime, _ = await make_runtime(_approval_manager=approval)
        runtime.run = run
        task = asyncio.create_task(session.send_message("列目录"))
        try:
            await asyncio.wait_for(pending.wait(), timeout=1)
            card, = approval.get_pending()
            assert card["session_id"] == session.session_id and card["tool_name"] == "execute_command"
            assert card["command"] == "ls -la" and card["workspace"] == session.workspace_path
            if decision == "approve":
                assert approval.approve(card["request_id"])
            else:
                assert approval.reject(card["request_id"], reason="不许")
            assert await asyncio.wait_for(task, timeout=1) == expected
        finally:
            await session.stop_consumer()


async def test_runtime_failure_marks_failed_turn_and_retry_resends(make_runtime):
    session, runtime, _ = await make_runtime()
    events = []

    async def fail(_host, _content):
        await runtime.close()
        raise CliRuntimeError("委托执行失败")

    runtime.run = fail
    try:
        with pytest.raises(CliRuntimeError):
            await session.send_message("会失败", event_callback=collector(events))
        assert session.status == "running" and session.failed_turn["retryable"] is True
        assert not session.delegate_connected
        assert session.record == []
        runtime.run = None
        reply = await session.retry_failed_turn(session.failed_turn["failure_id"], event_callback=collector(events))
    finally:
        await session.stop_consumer()

    assert reply == "完成" and session.failed_turn is None and session.last_error is None
    terminal_errors = [event for event in events if event["type"] == "error" and event.get("terminal")]
    assert terminal_errors and terminal_errors[0]["failed_turn"]["retryable"] is True
    assert runtime.connections == [None, session.external_session_id]
    assert session.record[0]["type"] == "user" and session.record[0]["content"] == "会失败"


async def test_auth_failure_is_recorded_as_public_session_error(make_runtime):
    session, runtime, _ = await make_runtime()
    events = []

    async def fail(_host, _content):
        raise CliProviderError("登录已失效", code="authentication_failed", status_code=401)

    runtime.run = fail
    try:
        with pytest.raises(CliProviderError):
            await session.send_message("登录失效", event_callback=collector(events))
    finally:
        await session.stop_consumer()

    assert session.last_error["code"] == "authentication_failed"
    assert session.last_error["provider_error_code"] == "provider_auth_failed"
    terminal = [event for event in events if event["type"] == "error" and event.get("terminal")]
    assert terminal and terminal[0]["code"] == "authentication_failed"


async def test_sub_session_routes_unreported_final_text_to_parent(make_runtime):
    routed = []

    async def route_message(**kwargs):
        routed.append(kwargs)
        return {"success": True}

    session, _, _ = await make_runtime(session_type="sub", parent_id="parent-1", route_message=route_message)
    try:
        assert await session.send_message("子任务") == "完成"
    finally:
        await session.stop_consumer()

    assert session.status == "completed"
    assert routed == [{
        "from_session_id": session.session_id, "to_session_id": "parent-1",
        "content": "完成", "kind": "turn_end",
    }]


async def test_runtime_fields_persist_and_disable_checkpoints(make_runtime, monkeypatch):
    from src.agent.session_catalog import SessionMetadata
    from src.agent.session_checkpoint import checkpoint_enabled

    session, runtime, registry = await make_runtime()
    await runtime.host.remember_external_session_id("ext-42")
    data = session.to_dict()
    assert data["runtime_kind"] == "cli_fixture" and data["external_session_id"] == "ext-42"
    restored = AgentSession.from_dict(data)
    assert restored.runtime_kind == "cli_fixture" and restored.external_session_id == "ext-42"
    assert restored.get_summary()["runtime_kind"] == "cli_fixture"
    summary = SessionMetadata.from_data(data).to_summary()
    assert summary["runtime_kind"] == "cli_fixture" and summary["external_session_id"] == "ext-42"
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", True)
    assert checkpoint_enabled(restored) is False
    native = AgentSession(session_type="main")
    assert "runtime_kind" not in native.to_dict() and native.get_summary()["runtime_kind"] == "native"
    info = session_runtime_info(restored, registry=registry)
    assert info["kind"] == "cli_fixture" and info["capabilities"]["workflow_node"] is False
    assert info["takeover"] == {"external_id": "ext-42", "cwd": session.workspace_path}
