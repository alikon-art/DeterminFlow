"""Workflow Agent 节点超时必须取消该节点自己的模型调用。

测试只使用 127.0.0.1 动态端口和合成模型，不读取真实密钥。
"""
from __future__ import annotations

import asyncio
import json
import os
import traceback
from pathlib import Path

import pytest

import src.config as config
from src.agent.definition import AgentDefinition
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.core.model_manager import ModelManager
from src.workflow.definition import WorkflowDef, WorkflowNode
from src.workflow.nodes.agent import AgentNode
from src.workflow.nodes.base import NodeContext
from src.workflow.runtime_models import NodeExecutionState
from tests.model_timeout_harness import RecordingMeter, bind_meter

_FORBIDDEN_PORTS = {5432, 18020, 18220, 18420, 18406, 18465, 55439}
_MARKERS = (
    "MODE-NOT-STARTED",
    "MODE-DELAY",
    "MODE-PARTIAL",
    "MODE-COMPLETE",
    "MODE-SIBLING",
    "MODE-CALLBACK",
)


class _HttpProbe:
    def __init__(self) -> None:
        self.requests: list[str] = []
        self.open_markers: set[str] = set()
        self._opened: dict[str, asyncio.Event] = {}
        self._closed: dict[str, asyncio.Event] = {}

    def _event(self, marker: str) -> asyncio.Event:
        return self._opened.setdefault(marker, asyncio.Event())

    async def wait_open(self, marker: str, timeout: float = 15) -> None:
        await asyncio.wait_for(self._event(marker).wait(), timeout)

    def opened(self, marker: str) -> None:
        self.requests.append(marker)
        self.open_markers.add(marker)
        self._closed.setdefault(marker, asyncio.Event()).clear()
        self._event(marker).set()

    def closed(self, marker: str) -> None:
        self.open_markers.discard(marker)
        self._closed.setdefault(marker, asyncio.Event()).set()

    async def wait_closed(self, marker: str) -> None:
        await asyncio.wait_for(self._closed.setdefault(marker, asyncio.Event()).wait(), 2)

    def count(self, marker: str) -> int:
        return self.requests.count(marker)


def _marker_of(body: bytes) -> str:
    for marker in _MARKERS:
        if marker.encode() in body:
            return marker
    return "UNKNOWN"


def _sse(text: str, finish: str | None = None) -> bytes:
    payload = {
        "id": "chatcmpl-synthetic",
        "object": "chat.completion.chunk",
        "choices": [{
            "index": 0,
            "delta": {"content": text} if text else {},
            "finish_reason": finish,
        }],
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


async def _read_http(reader: asyncio.StreamReader) -> tuple[bytes, bytes]:
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = await reader.read(4096)
        if not chunk:
            return data, b""
        data += chunk
        if len(data) > 1024 * 1024:
            raise RuntimeError("synthetic request header is too large")
    header, rest = data.split(b"\r\n\r\n", 1)
    length = 0
    for line in header.split(b"\r\n"):
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":", 1)[1].strip())
    while len(rest) < length:
        chunk = await reader.read(length - len(rest))
        if not chunk:
            break
        rest += chunk
    return header, rest[:length]


async def _wait_peer_closed(reader: asyncio.StreamReader) -> None:
    try:
        while await reader.read(1024):
            pass
    except (ConnectionResetError, BrokenPipeError, asyncio.IncompleteReadError):
        return


def _serve(probe: _HttpProbe):
    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        marker = "UNKNOWN"
        try:
            _header, body = await _read_http(reader)
            marker = _marker_of(body)
            probe.opened(marker)
            if marker == "MODE-COMPLETE":
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Cache-Control: no-cache\r\n"
                    b"Connection: close\r\n\r\n"
                )
                writer.write(_sse("ok-token"))
                writer.write(_sse("", "stop"))
                writer.write(b"data: [DONE]\n\n")
                await writer.drain()
            elif marker == "MODE-PARTIAL":
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Cache-Control: no-cache\r\n"
                    b"Connection: keep-alive\r\n\r\n"
                )
                writer.write(_sse("partial-token"))
                await writer.drain()
                await _wait_peer_closed(reader)
            else:
                await _wait_peer_closed(reader)
        finally:
            probe.closed(marker)
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                return

    return handler


async def _start_probe() -> tuple[asyncio.Server, _HttpProbe, int]:
    probe = _HttpProbe()
    server = await asyncio.start_server(_serve(probe), "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    if port in _FORBIDDEN_PORTS:
        server.close()
        await server.wait_closed()
        raise RuntimeError(f"dynamic port collided with a reserved port: {port}")
    return server, probe, port


def _use_direct_loopback(monkeypatch) -> None:
    """假服务必须看到本进程的 TCP 连接。系统 HTTP 代理会把断开留在代理上游。"""
    for key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")


def _install_fake_model(monkeypatch, tmp_path: Path, port: int) -> None:
    _use_direct_loopback(monkeypatch)
    config_dir = tmp_path / "config"
    data_dir = tmp_path / "data" / "sessions"
    config_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "models_config.json"
    config_path.write_text(json.dumps({
        "default_params": {
            "thinking_enabled": False,
            "reasoning_effort": "low",
            "temperature": 0,
            "top_p": 1.0,
            "presence_penalty": 0.0,
            "thinking_budget": None,
        },
        "retry": {"max_retries": 3, "delays": [5, 15, 30]},
        "providers": {
            "localfake": {
                "name": "synthetic",
                "provider_type": "openai_compatible",
                "base_url": f"http://127.0.0.1:{port}/v1",
                "api_key": "synthetic-local-not-a-real-key",
                "models": ["fake-model"],
                "models_config": {
                    "fake-model": {
                        "provider_type": "openai_compatible",
                        "maxContextTokens": 8000,
                    },
                },
            },
        },
    }), encoding="utf-8")
    monkeypatch.setenv("DETERMINFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DETERMINFLOW_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("DETERMINFLOW_MODELS_CONFIG_FILE", str(config_path))
    from src.agent import session as session_module
    from src.core import model_manager as model_manager_module

    monkeypatch.setattr(session_module, "SESSIONS_DIR", data_dir)
    monkeypatch.setattr(
        model_manager_module,
        "_model_manager",
        ModelManager(str(config_path)),
    )


def _definition(agent_type: str) -> AgentDefinition:
    return AgentDefinition(
        agent_type=agent_type,
        description="synthetic",
        tools=[],
        model="localfake:fake-model",
        max_turns=2,
        include_skills=False,
        include_rules=False,
        system_prompt_template="",
    )


def _session_manager(monkeypatch) -> tuple[SessionManager, list]:
    monkeypatch.setattr("src.agent.definition.get_agent_definition", _definition)
    monkeypatch.setattr(
        "src.agent.definition.get_default_agent_definition",
        lambda: _definition("default"),
    )
    manager = SessionManager()

    class _Prompt:
        def build(self, _agent_type, **_kwargs) -> str:
            return "synthetic workflow prompt"

    class _Stopped:
        def __init__(self) -> None:
            self.calls: list = []

        def _load_task(self, _workflow_id: str, _task_id: str) -> None:
            # Direct AgentNode tests do not persist a Task. A real manager's
            # lookup returns None for that same missing-Task case.
            return None

        async def stop_task(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return {"success": True}

    manager.set_builders(_Prompt(), None)
    manager._preserve_external_workflow_runtime = True
    stopped = _Stopped()
    manager._workflow_manager = stopped
    return manager, stopped.calls


def _context(manager: SessionManager, message: str, *, approval: bool = False) -> NodeContext:
    node = WorkflowNode(
        id="node-under-test",
        node_type="agent",
        agent_type="default",
        first_message=message,
        auto_flow=True,
        enable_complete_node_task=False,
        model_override="localfake:fake-model",
    )
    definition = WorkflowDef(workflow_id="wf-timeout", name="timeout", nodes=[node])
    return NodeContext(
        definition=definition,
        node_def=node,
        node_state=NodeExecutionState(node_id=node.id),
        session_manager=manager,
        needs_approval=approval,
        parent_id="main-timeout",
        workflow_id=definition.workflow_id,
        task_id="task-shared",
    )


async def _stop_sessions(manager: SessionManager) -> None:
    from src.agent.session import _persistence_manager

    for session_id, session in list(manager.sessions.items()):
        _persistence_manager.unregister(session_id)
        task = manager._sub_tasks.get(session_id)
        if task is not None and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(task, timeout=2)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass
        if getattr(session, "invocation_active", False):
            try:
                await session.cancel_active_invocation(timeout=2)
            except Exception:
                pass
        stop = getattr(session, "stop_consumer", None)
        if callable(stop):
            await stop()


def _spy_retry_sleep(monkeypatch) -> list:
    """只记录 llm_client 的 provider 重试等待，其他 asyncio.sleep 照常执行。"""
    sleeps: list = []
    import src.core.llm_client as llm_client

    current_sleep = llm_client.asyncio.sleep
    original_sleep = getattr(current_sleep, "_original_sleep", current_sleep)

    async def spy(delay, result=None):
        retry_wait = any(
            frame.name in {"ainvoke_with_retry", "astream_with_retry"}
            and frame.filename.endswith(os.path.join("src", "core", "llm_client.py"))
            for frame in traceback.extract_stack()
        )
        if retry_wait:
            sleeps.append(delay)
            return result
        return await original_sleep(delay, result)

    spy._original_sleep = original_sleep
    monkeypatch.setattr(llm_client.asyncio, "sleep", spy)
    return sleeps


async def _run_node(manager: SessionManager, message: str, timeout: float, monkeypatch):
    monkeypatch.setattr(
        "src.workflow.nodes.agent.WORKFLOW_NODE_TIMEOUT_SECONDS",
        timeout,
    )
    return await asyncio.wait_for(
        AgentNode().execute(_context(manager, message)),
        timeout=30,
    )


@pytest.fixture
def meter():
    recorder = RecordingMeter()
    bind_meter(recorder)
    try:
        yield recorder
    finally:
        bind_meter()


def test_workflow_node_has_its_own_default_timeout():
    from src.config import WORKFLOW_NODE_TIMEOUT_SECONDS

    assert WORKFLOW_NODE_TIMEOUT_SECONDS == 1800


def test_timeout_before_model_start_never_opens_http(tmp_path, monkeypatch, meter):
    # Checkpoint off keeps termination_requested and the legacy timeout error.
    # Enabled stop does not seal the session with that abort flag.
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)

    async def scenario():
        server, probe, port = await _start_probe()
        release = asyncio.Event()
        entered = asyncio.Event()
        original = AgentSession.send_message

        async def gated(self, content, *args, **kwargs):
            if "MODE-NOT-STARTED" in str(content):
                entered.set()
                await release.wait()
            return await original(self, content, *args, **kwargs)

        monkeypatch.setattr(AgentSession, "send_message", gated)
        _install_fake_model(monkeypatch, tmp_path, port)
        sleeps = _spy_retry_sleep(monkeypatch)
        manager, stopped = _session_manager(monkeypatch)
        owners: list = []
        original_create = manager.create_sub_session

        async def remember_create(*args, **kwargs):
            created = await original_create(*args, **kwargs)
            owners.append(manager._sub_tasks.get(created.get("session_id")))
            return created

        manager.create_sub_session = remember_create
        try:
            result = await _run_node(manager, "MODE-NOT-STARTED", 0.4, monkeypatch)
            session = manager.sessions[result.session_id]
            owner = owners[0] if owners else None
            release.set()
            if owner is not None and not owner.done():
                try:
                    await asyncio.wait_for(owner, timeout=2)
                except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                    pass
            return result, session, owner, probe, sleeps, stopped, entered.is_set()
        finally:
            release.set()
            await _stop_sessions(manager)
            server.close()
            await server.wait_closed()

    result, session, owner, probe, sleeps, stopped, entered = asyncio.run(scenario())
    assert result.status == "failed"
    assert "超时" in result.error
    assert probe.count("MODE-NOT-STARTED") == 0
    assert sleeps == []
    assert meter.reports == []
    assert stopped == []
    assert session.termination_requested is True
    assert session.invocation_active is False
    assert entered is True
    assert owner is not None and owner.done()


def test_timeout_closes_delayed_and_partial_streams_without_retry(
    tmp_path, monkeypatch, meter,
):
    # Checkpoint off keeps the legacy timeout error and termination_requested.
    # Enabled model cancellation leaves a resumable native checkpoint.
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)

    async def one(marker: str, forbidden_text: str):
        server, probe, port = await _start_probe()
        _install_fake_model(monkeypatch, tmp_path, port)
        sleeps = _spy_retry_sleep(monkeypatch)
        manager, stopped = _session_manager(monkeypatch)
        from src.web.event_bus import event_bus

        captured: list[dict] = []
        original_emit = event_bus.emit_chat

        async def capture(event: dict):
            captured.append(dict(event))
            await original_emit(event)

        monkeypatch.setattr(event_bus, "emit_chat", capture)
        try:
            result = await _run_node(manager, marker, 1.5, monkeypatch)
            session = manager.sessions[result.session_id]
            await probe.wait_closed(marker)
            return result, session, probe, sleeps, stopped, captured
        finally:
            await _stop_sessions(manager)
            server.close()
            await server.wait_closed()

    async def scenario():
        delayed = await one("MODE-DELAY", "")
        partial = await one("MODE-PARTIAL", "partial-token")
        return delayed, partial

    delayed, partial = asyncio.run(scenario())
    for result, session, probe, sleeps, stopped, captured in (delayed, partial):
        marker = "MODE-PARTIAL" if probe.count("MODE-PARTIAL") else "MODE-DELAY"
        assert result.status == "failed"
        assert "超时" in result.error
        assert probe.count(marker) == 1
        assert marker not in probe.open_markers
        assert sleeps == []
        assert stopped == []
        assert session.invocation_active is False
        assert session.termination_requested is True
        assert all(
            "partial-token" not in str(item.get("content", ""))
            for item in session.record
        )
        ends = [
            event for event in captured
            if event.get("type") == "stream_end" and event.get("session_id") == result.session_id
        ]
        assert len(ends) == 1
        assert ends[0]["outcome"] == "cancelled"
    cancelled = [item for item in meter.reports if item.status == "cancelled"]
    assert len(cancelled) == 2
    assert all(item.status != "completed" for item in meter.reports)


def test_completion_within_timeout_leaves_the_call_open_until_it_finishes(
    tmp_path, monkeypatch, meter,
):
    async def scenario():
        server, probe, port = await _start_probe()
        _install_fake_model(monkeypatch, tmp_path, port)
        sleeps = _spy_retry_sleep(monkeypatch)
        manager, stopped = _session_manager(monkeypatch)
        try:
            result = await _run_node(manager, "MODE-COMPLETE", 5, monkeypatch)
            session = manager.sessions[result.session_id]
            return result, session, probe, sleeps, stopped
        finally:
            await _stop_sessions(manager)
            server.close()
            await server.wait_closed()

    result, session, probe, sleeps, stopped = asyncio.run(scenario())
    assert result.status == "completed"
    assert probe.count("MODE-COMPLETE") == 1
    assert sleeps == []
    assert stopped == []
    assert session.termination_requested is False
    assert [item.status for item in meter.reports] == ["completed"]


def test_timeout_releases_hanging_approval_without_a_second_request(monkeypatch):
    async def scenario():
        manager = SessionManager()
        routed: list[str] = []
        pushes: list[str] = []

        async def route_message(**kwargs):
            routed.append(kwargs["content"])
            return {"success": True}

        manager.route_message = route_message
        main = AgentSession(session_id="main-timeout", session_type="main", agent_type="test")
        manager.sessions[main.session_id] = main

        async def create_sub_session(**kwargs):
            session = AgentSession(
                session_id="sub-approval",
                session_type="sub",
                agent_type="test",
                task_id="task-shared",
                workflow_id="wf-timeout",
            )

            async def enqueue(*_args, **_kwargs):
                raise AssertionError("超时后不能把拒绝再送回子会话")

            session.enqueue = enqueue
            manager.sessions[session.session_id] = session

            async def owner():
                kwargs["on_auto_complete"](session.session_id, "draft", "success", "")
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    kwargs["on_auto_complete"](session.session_id, "late", "success", "")
                    raise

            manager._sub_tasks[session.session_id] = asyncio.create_task(owner())
            return {"success": True, "session_id": session.session_id}

        manager.create_sub_session = create_sub_session
        engine = type("Engine", (), {})()
        engine._pending_approvals = {}
        engine._approval_results = {}
        monkeypatch.setattr("src.workflow.engine.get_current_engine", lambda: engine)
        def remember_push(_workflow_id, _node_id, _session_id, _summary, status, _error):
            pushes.append(status)

        monkeypatch.setattr(AgentNode, "_push_node_status", staticmethod(remember_push))
        monkeypatch.setattr(
            "src.workflow.nodes.agent.WORKFLOW_NODE_TIMEOUT_SECONDS",
            0.8,
        )
        try:
            result = await asyncio.wait_for(
                AgentNode().execute(_context(manager, "approval", approval=True)),
                timeout=15,
            )
            return result, routed, pushes, dict(engine._pending_approvals)
        finally:
            await _stop_sessions(manager)

    result, routed, pushes, pending = asyncio.run(scenario())
    assert result.status == "failed"
    assert "超时" in result.error
    assert len(routed) == 1
    assert "late" not in routed[0]
    assert "success" not in pushes
    assert pending == {}


def test_cancel_callback_error_still_closes_one_http_call(tmp_path, monkeypatch, meter):
    # Checkpoint off keeps cancel_active_invocation and the legacy timeout error.
    # Enabled workflow timeout uses stop_checkpoint instead of that abort API.
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)

    async def scenario():
        server, probe, port = await _start_probe()
        _install_fake_model(monkeypatch, tmp_path, port)
        sleeps = _spy_retry_sleep(monkeypatch)
        manager, stopped = _session_manager(monkeypatch)
        from src.web.event_bus import event_bus

        captured: list[dict] = []
        original_emit = event_bus.emit_chat
        original_cancel = AgentSession.cancel_active_invocation

        async def capture(event: dict):
            captured.append(dict(event))
            if event.get("type") == "stream_end" and event.get("outcome") == "cancelled":
                raise RuntimeError("cancel callback failed")
            await original_emit(event)

        async def cancel_and_fail(self, timeout: float = 5.0):
            result = await original_cancel(self, timeout=timeout)
            if getattr(self, "node_id", "") == "node-under-test":
                raise RuntimeError("cancel callback failed")
            return result

        monkeypatch.setattr(event_bus, "emit_chat", capture)
        monkeypatch.setattr(AgentSession, "cancel_active_invocation", cancel_and_fail)
        try:
            result = await _run_node(manager, "MODE-CALLBACK", 1.5, monkeypatch)
            session = manager.sessions[result.session_id]
            await probe.wait_closed("MODE-CALLBACK")
            return result, session, probe, sleeps, stopped, captured
        finally:
            await _stop_sessions(manager)
            server.close()
            await server.wait_closed()

    result, session, probe, sleeps, stopped, captured = asyncio.run(scenario())
    assert result.status == "failed"
    assert "超时" in result.error
    assert probe.count("MODE-CALLBACK") == 1
    assert "MODE-CALLBACK" not in probe.open_markers
    assert sleeps == []
    assert stopped == []
    assert session.invocation_active is False
    ends = [event for event in captured if event.get("type") == "stream_end"]
    assert len(ends) == 1
    assert ends[0]["outcome"] == "cancelled"
    assert [item.status for item in meter.reports] == ["cancelled"]


def test_same_task_parallel_node_keeps_its_http_call(tmp_path, monkeypatch, meter):
    async def scenario():
        server, probe, port = await _start_probe()
        _install_fake_model(monkeypatch, tmp_path, port)
        sleeps = _spy_retry_sleep(monkeypatch)
        manager, stopped = _session_manager(monkeypatch)
        sibling = await manager.create_sub_session(
            task_description="MODE-SIBLING",
            agent_type="default",
            is_workflow_node=True,
            workflow_id="wf-timeout",
            task_id="task-shared",
            node_id="sibling-node",
            auto_flow=True,
            enable_complete_node_task=False,
            model_override="localfake:fake-model",
            on_node_complete=lambda *_args: None,
            on_auto_complete=lambda *_args: None,
        )
        await probe.wait_open("MODE-SIBLING")
        try:
            result = await _run_node(manager, "MODE-DELAY", 1.5, monkeypatch)
            sibling_session = manager.sessions[sibling["session_id"]]
            observed = (
                probe.open_markers.copy(),
                sibling_session.invocation_active,
                sibling_session.termination_requested,
                probe.count("MODE-DELAY"),
                probe.count("MODE-SIBLING"),
                list(stopped),
                list(sleeps),
                result,
                [item.status for item in meter.reports],
            )
            return observed
        finally:
            await _stop_sessions(manager)
            server.close()
            await server.wait_closed()

    open_markers, active, sealed, delay_count, sibling_count, stopped, sleeps, result, statuses = asyncio.run(scenario())
    assert result.status == "failed"
    assert delay_count == 1
    assert sibling_count == 1
    assert "MODE-SIBLING" in open_markers
    assert "MODE-DELAY" not in open_markers
    assert active is True
    assert sealed is False
    assert sleeps == []
    assert stopped == []
    assert statuses == ["cancelled"]
