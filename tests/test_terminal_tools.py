from __future__ import annotations

import asyncio
import base64
import json
import shlex
import shutil
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src import config
from src.agent import session as session_module, session_lifecycle
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.cli_agent.bridge_routes import router as bridge_router
from src.cli_agent.session_tokens import session_tokens
from src.cli_agent.tool_bridge_policy import bridged_tools
from src.core.approval_manager import ApprovalManager
from src.session.context import _session_ctx
from src.terminal import manager as terminal_service
from src.terminal.manager import RootSession, TerminalManager
from src.terminal.session import TerminalError
from src.tools.terminal_tools import TERMINAL_TOOL_NAMES, create_terminal_tool


def _session(sessions, path, sid, *, parent=None, kind="main", agent="main", **kwargs):
    session = AgentSession(
        session_id=sid, session_type=kind, parent_id=parent,
        agent_type=agent, workspace_path=str(path) if path else None, **kwargs,
    )
    sessions.register_runtime_session(session)
    return session


@contextmanager
def _caller(session):
    token = _session_ctx.set({
        "session": session, "session_id": session.session_id, "runtime_scope": session.runtime_scope,
        "agent_type": session.agent_type, "workspace_path": session.workspace_path,
    })
    try:
        yield
    finally:
        _session_ctx.reset(token)


class Harness:
    def __init__(self, path):
        self.cwd = path
        self.manager = TerminalManager()
        self.sessions = SessionManager()
        self.root = _session(self.sessions, path, "root")
        self.child = _session(self.sessions, path / "child", "child", parent="root", kind="sub", agent="coder")
        self.approvals = ApprovalManager()
        self.tools = {
            name: create_terminal_tool(name, self.sessions, self.approvals) for name in sorted(TERMINAL_TOOL_NAMES)
        }

    async def call(self, name, *, session=None, **kwargs):
        with _caller(session or self.child):
            result = await self.tools[f"terminal_{name}"].ainvoke(kwargs)
        return json.loads(result) if isinstance(result, str) else result

    async def create(self):
        return await self.manager.create(RootSession("root", str(self.cwd)))


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TERMINAL_ENABLED", True)
    monkeypatch.setattr(config, "CODING_CMD_MODE", "allow_all")
    monkeypatch.setattr(config, "CODING_PATH_SANDBOX_ENABLED", False)
    monkeypatch.delenv("DETERMINFLOW_RUNTIME_ROLE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SHELL", "/bin/bash")
    monkeypatch.setenv("BASH_SILENCE_DEPRECATION_MESSAGE", "1")
    for module in (session_module, session_lifecycle):
        monkeypatch.setattr(module, "SESSIONS_DIR", tmp_path / "sessions")
    (tmp_path / "child").mkdir()
    harness = Harness(tmp_path)
    monkeypatch.setattr(terminal_service, "terminal_manager", harness.manager)
    yield harness
    persistence = session_module._persistence_manager
    for session_id, session in harness.sessions.sessions.items():
        if persistence._sessions.get(session_id) is session:
            persistence.unregister(session_id)


async def _until(predicate, timeout=2):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.01)


@pytest.mark.anyio
async def test_shared_terminal_tools_input_text_cursors_and_close(setup):
    h = setup
    (h.cwd / "target").mkdir()
    try:
        first = await h.call("run", cwd="target", command="printf 'FIRST_%s\\n' VALUE")
        assert first["ok"] and first["ended"] == "exit" and first["exit_code"] == 0
        assert "FIRST_VALUE" in first["output"]
        tid = first["terminal_id"]
        listing = await h.call("list", session=h.root)
        assert listing["ok"] and [term["id"] for term in listing["terminals"]] == [tid]
        assert listing["terminals"][0]["cwd"] == str((h.cwd / "target").resolve())
        assert listing["terminals"][0]["controller"] == "agent"
        other = _session(h.sessions, h.cwd, "other")
        denied = await h.call("read", session=other, terminal_id=tid)
        assert denied["ok"] is False and denied["error"]

        term = h.manager.get("root", tid)
        assert (await h.call("read", terminal_id=tid, lines=5))["ok"]
        await _until(term.is_idle)
        interactive = await h.call(
            "run", command="""read answer; printf 'REPLY_%s\\n' "$answer" """, wait="none", cwd="ignored",
        )
        assert interactive["ended"] == "none" and interactive["terminal_id"] == tid
        await _until(lambda: term.busy)
        assert await h.call("write", terminal_id=tid, text="accepted", keys=["enter"]) == {"ok": True}
        delta = await h.call("read", terminal_id=tid, since_last_read=True, wait_ms=1500, pattern="REPLY_accepted")
        assert delta["ended"] == "pattern" and "REPLY_accepted" in delta["output"]
        assert "FIRST_VALUE" not in delta["output"]
        root_read = await h.call("read", session=h.root, terminal_id=tid, since_last_read=True)
        assert "FIRST_VALUE" in root_read["output"] and "REPLY_accepted" in root_read["output"]
        unseen = await h.call("read", terminal_id=tid, since_last_read=True, pattern="unseen", wait_ms=30)
        assert unseen["ended"] == "timeout" and "REPLY_accepted" not in unseen["output"]

        await _until(term.is_idle)
        await h.call("write", terminal_id=tid, text="exit", keys=["enter"])
        await _until(lambda: not term.running)
        await h.manager.restart("root", tid)
        reset = await h.call("read", terminal_id=tid, since_last_read=True)
        assert reset["cursor_reset"] is True
        assert await h.call("stop", terminal_id=tid, mode="close") == {"ok": True}
        assert await h.call("list") == {"ok": True, "terminals": []}
    finally:
        await h.manager.shutdown()


@pytest.mark.anyio
async def test_bounded_command_waits_pattern_failure_and_busy_rejection(setup):
    h = setup
    try:
        ready = await h.call("run", command="printf 'READY_%s\\n' LIVE; sleep 4", wait="pattern", pattern="READY_LIVE")
        tid = ready["terminal_id"]
        term = h.manager.get("root", tid)
        assert ready["ended"] == "pattern" and ready["still_running"] is True
        await _until(lambda: term.foreground_group() not in (None, term.pid))
        assert await h.call("run", command="true", terminal_id=tid) == {
            "ok": False, "error": "终端忙碌或输入行已被占用，请切换终端或先中断", "foreground": "printf",
        }
        assert await h.call("stop", terminal_id=tid, mode="interrupt") == {"ok": True}
        await _until(term.is_idle)
        timed_out = await h.call("run", terminal_id=tid, command="sleep 4", timeout_seconds=0.12)
        assert timed_out["ended"] == "timeout" and timed_out["still_running"] is True and term.busy
        await h.call("stop", terminal_id=tid, mode="interrupt")
        await _until(term.is_idle)

        missed = await h.call("run", terminal_id=tid, command="false", wait="pattern", pattern="^false$")
        assert missed["ended"] == "exit" and missed["exit_code"] == 1 and not missed["still_running"]
        await _until(term.is_idle)
        syntax = await h.call("run", terminal_id=tid, command=")")
        assert syntax["ended"] == "exit" and syntax["exit_code"] != 0 and "syntax error" in syntax["output"]
        await _until(term.is_idle)
        empty = await h.call("run", terminal_id=tid, command="", timeout_seconds=0.4)
        assert empty["ended"] == "exit" and empty["exit_code"] is not None
        assert (await h.call("run", command="true", timeout_seconds=601))["ok"] is False
    finally:
        await h.manager.shutdown()


@pytest.mark.anyio
async def test_shell_without_boundaries_matches_output_and_reports_idle(setup, monkeypatch):
    h = setup
    monkeypatch.setenv("SHELL", "/bin/sh")
    try:
        term = await h.create()
        assert term.boundaries is False

        echo_only = await h.call(
            "run", terminal_id=term.id, command="printf 'ACTUAL_%s\\n' OUTPUT",
            wait="pattern", pattern="printf .*OUTPUT", timeout_seconds=0.12,
        )
        assert echo_only["ended"] == "timeout"
        await _until(term.is_idle)
        result = await h.call("run", terminal_id=term.id, command="sleep 4")
        assert result["ended"] == "idle" and result["still_running"] is None and result["exit_code"] is None
        assert term.foreground_group() not in (None, term.pid)
        await h.call("stop", terminal_id=term.id, mode="interrupt")
        await _until(term.is_idle)
    finally:
        await h.manager.shutdown()


@pytest.mark.anyio
async def test_approval_denial_and_post_approval_busy_write_nothing(setup, monkeypatch):
    h = setup
    try:
        term = await h.create()
        h.manager.write("root", term.id, "cd child\r", controller="user")
        await _until(lambda: term.current_cwd == str((h.cwd / "child").resolve()) and term.is_idle())
        monkeypatch.setattr(config, "CODING_CMD_MODE", "approve_all")
        for approve in (False, True):
            baseline = term.raw.end
            running = asyncio.create_task(h.call("run", terminal_id=term.id, command="echo APPROVED_COMMAND"))
            await _until(lambda: bool(h.approvals.pending_approvals))
            request = next(iter(h.approvals.pending_approvals.values()))
            assert request.session_id == h.child.session_id and request.tool_name == "terminal_run"
            assert request.workspace == term.current_cwd
            assert term.raw.end == baseline
            if approve:
                h.manager.write("root", term.id, "unfinished", controller="user")
                await _until(lambda: "unfinished" in term.read_text().text)
                baseline = term.raw.end
                assert h.approvals.approve(request.request_id)
            else:
                assert h.approvals.reject(request.request_id)
            result = await asyncio.wait_for(running, 2)
            assert result["ok"] is False and ("忙碌" if approve else "拒绝") in result["error"]
            assert term.raw.end == baseline
    finally:
        await h.manager.shutdown()


@pytest.mark.anyio
@pytest.mark.parametrize("stop", ["abort", "cancel"])
async def test_wait_cancellation_interrupts_only_its_command(setup, stop):
    h = setup
    waiter = None
    try:
        term = await h.create()
        waiter = asyncio.create_task(h.call("run", terminal_id=term.id, command="sleep 4"))
        await _until(lambda: term.busy and term.foreground_group() not in (None, term.pid))
        if stop == "cancel":
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
        else:
            h.child._abort_requested = True
            assert (await asyncio.wait_for(waiter, 1))["ended"] == "stopped"
            h.child._abort_requested = False
        await _until(term.is_idle)
        result = await h.call("run", terminal_id=term.id, command="true")
        assert result["exit_code"] == 0
    finally:
        if waiter is not None and not waiter.done():
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)
        await h.manager.shutdown()


@pytest.mark.anyio
async def test_cancelled_wait_does_not_interrupt_following_user_command(setup, monkeypatch):
    h = setup
    waiter = None
    try:
        term = await h.create()
        waiting = asyncio.Event()
        resume = asyncio.Event()

        async def pause_wait(_timeout):
            waiting.set()
            await resume.wait()
            return True

        monkeypatch.setattr(term, "wait_progress", pause_wait)
        waiter = asyncio.create_task(h.call("run", terminal_id=term.id, command="true"))
        await asyncio.wait_for(waiting.wait(), 2)
        await _until(lambda: term.command_seq == 1 and not term.busy)
        h.manager.write("root", term.id, "sleep 0.35; printf 'USER_%s\\n' DONE\r", controller="user")
        await _until(lambda: term.command_seq == 2 and term.busy and term.foreground_group() not in (None, term.pid))
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        await _until(lambda: "USER_DONE" in term.read_text().text)
    finally:
        if waiter is not None and not waiter.done():
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)
        await h.manager.shutdown()


@pytest.mark.anyio
async def test_delete_preserves_failure_envelope_if_terminal_cleanup_fails(setup, monkeypatch):
    h = setup
    try:
        root = _session(h.sessions, h.cwd, "parentless", kind="sub")
        await h.manager.create(RootSession(root.session_id, root.workspace_path))

        async def failed_close(_root_id):
            raise TerminalError(409, "终端进程未能关闭")

        monkeypatch.setattr(h.manager, "close_root", failed_close)
        assert await h.sessions.delete_session(root.session_id) == {
            "success": False, "message": "终端进程未能关闭",
        }
        assert h.sessions.get_session(root.session_id) is root
    finally:
        await h.manager.shutdown()


def test_cli_bridge_advertises_no_terminal_tool_without_group_config(setup):
    h = setup
    from src.mcp.tool_adapter import create_session_tools

    allowed = next(tool for tool in create_session_tools(h.sessions) if tool.name == "check_main_progress")
    session = AgentSession(session_id="cli-visible", session_type="sub")
    from src.session_runtime.host import SessionHost

    host = SessionHost(session, append_prompt="", workspace_path=str(h.cwd))
    session.attach_delegate_runtime(
        SimpleNamespace(kind="cli_fixture"), host=host,
        tools=bridged_tools([*h.tools.values(), allowed], None),
    )
    app = FastAPI()
    app.include_router(bridge_router)
    app.state.session_manager = SimpleNamespace(sessions={session.session_id: session})
    token = session_tokens.issue(session.session_id)
    try:
        with TestClient(app, client=("127.0.0.1", 40000)) as client:
            response = client.get("/api/cli-bridge/tools", headers={"Authorization": f"Bearer {token}"})
            assert response.status_code == 200
            assert [spec["name"] for spec in response.json()["tools"]] == ["check_main_progress"]
    finally:
        session_tokens.revoke(session.session_id)


class RecordingModel:
    def bind_tools(self, tools, **_kwargs):
        self.names = [tool["function"]["name"] if isinstance(tool, dict) else tool.name for tool in tools]
        return self


def test_model_tool_visibility_follows_effective_permissions_and_session_scope(setup, monkeypatch):
    from copy import deepcopy
    from dataclasses import replace
    from pathlib import Path

    from src.agent import definition
    from src.session.tool_assembler import ToolAssembler
    from src.tools.registry import ToolRegistry, register_all_tool_factories
    from src.workflow.runtime import effective_agent_definition_sha256

    h = setup
    agents = json.loads(Path("config/agents_config.json").read_text())["agents"]

    def permission_sample(tools, disallowed_tools=None):
        # 出厂配置已把 coder / reviewer / researcher 合并进 subagent。
        # 这三份样例只保留本用例要断言的工具权限，其余字段沿用 subagent。
        sample = deepcopy(agents["subagent"])
        sample["prompt_template"] = "subagent"
        sample["tools"] = tools
        if disallowed_tools is not None:
            sample["disallowed_tools"] = disallowed_tools
        return sample

    agents.update({
        "coder": permission_sample([
            "read_file", "write_to_file", "replace_in_file", "search_files",
            "list_files", "list_code_definitions", "execute_command",
        ]),
        "reviewer": permission_sample(
            [
                "read_file", "search_files", "list_files", "list_code_definitions",
                "execute_command", "send_message",
            ],
            ["write_to_file", "replace_in_file", "apply_diff"],
        ),
        "researcher": permission_sample([
            "read_file", "list_files", "search_file", "search_files",
            "list_code_definitions", "send_message", "write_to_file",
        ]),
    })
    definitions = {key: definition._config_to_definition(key, agents[key]) for key in ("main", "coder", "reviewer", "researcher")}
    hashes = {agent: effective_agent_definition_sha256(agents[agent]) for agent in definitions}
    monkeypatch.setattr(definition, "get_agent_definition", definitions.get)
    monkeypatch.setattr(config, "CODING_TOOLS_ENABLED", True)
    registry = ToolRegistry(str(h.cwd / "missing-tool-groups.json"))
    register_all_tool_factories(
        registry, mcp_client=SimpleNamespace(get_tools=lambda: []),
        session_manager=h.sessions, approval_manager=h.approvals,
    )
    assert TERMINAL_TOOL_NAMES <= registry.get_factory_names()
    assert {registry.get_tool_group_id(name) for name in TERMINAL_TOOL_NAMES} == {"terminal"}
    assembler = ToolAssembler(h.sessions, registry)
    workflow = _session(h.sessions, h.cwd, "wf", runtime_scope="workflow")
    reviewer = _session(h.sessions, h.cwd, "reviewer", parent="root", kind="sub", agent="reviewer")
    researcher = _session(h.sessions, h.cwd, "researcher", parent="root", kind="sub", agent="researcher")
    node = _session(h.sessions, h.cwd, "node", parent="wf", kind="sub", agent="coder", runtime_scope="workflow")
    delegated = _session(h.sessions, h.cwd, "delegated", parent="wf", kind="sub", agent="coder")
    cron = _session(h.sessions, h.cwd, "cron", kind="sub", agent="coder")
    cron._checkpoint_kind = "cron"
    no_cwd = _session(h.sessions, None, "no-cwd")
    history = _session(h.sessions, h.cwd, "history", lifecycle_profile="historical_conversation")

    def assemble(session, *, node=False, agent=None, recovered=False):
        agent = agent or definitions[session.agent_type]
        if recovered:
            return assembler.filter_terminal_tools(
                registry.instantiate_all(), session=session, agent_definition=agent, startup_recovery=True,
            )
        return assembler.build(
            session.agent_type, session=session, agent_definition=agent,
            workspace_path=session.workspace_path or "", is_workflow_node=node,
        )

    def names_bound(session, tools):
        model = RecordingModel()
        session.setup_graph(llm=model, tools=tools)
        return model.names

    for session, visible, node_flag in (
        (h.root, TERMINAL_TOOL_NAMES, False),
        (h.child, TERMINAL_TOOL_NAMES, False),
        (reviewer, TERMINAL_TOOL_NAMES, False),
        (researcher, set(), False),
        (workflow, set(), False),
        (node, set(), True),
        (delegated, set(), False),
        (cron, set(), False),
        (history, set(), False),
        (no_cwd, set(), False),
    ):
        actual = names_bound(session, assemble(session, node=node_flag))
        assert set(actual) & TERMINAL_TOOL_NAMES == visible, session.session_id
        with monkeypatch.context() as off:
            off.setattr(config, "TERMINAL_ENABLED", False)
            baseline = names_bound(session, assemble(session, node=node_flag))
        assert [name for name in actual if name not in TERMINAL_TOOL_NAMES] == baseline
    disabled_one = replace(definitions["coder"], disallowed_tools=["terminal_write"])
    assert set(names_bound(h.child, assemble(h.child, agent=disabled_one))) & TERMINAL_TOOL_NAMES == (
        TERMINAL_TOOL_NAMES - {"terminal_write"}
    )
    recovered = names_bound(h.root, assemble(h.root, recovered=True))
    assert set(recovered) & TERMINAL_TOOL_NAMES == TERMINAL_TOOL_NAMES
    unavailable = names_bound(no_cwd, assemble(no_cwd, recovered=True))
    assert [name for name in recovered if name not in TERMINAL_TOOL_NAMES] == unavailable
    assert hashes == {agent: effective_agent_definition_sha256(agents[agent]) for agent in definitions}

    monkeypatch.setattr(config, "TERMINAL_ENABLED", False)
    off_registry = ToolRegistry(str(h.cwd / "missing-tool-groups.json"))
    register_all_tool_factories(
        off_registry, mcp_client=SimpleNamespace(get_tools=lambda: []), session_manager=h.sessions,
    )
    assert not (TERMINAL_TOOL_NAMES & off_registry.get_factory_names())


@pytest.mark.anyio
async def test_unloaded_main_binds_terminal_tools_after_reloading_from_disk(setup, monkeypatch):
    from src.agent.definition import AgentDefinition
    from src.session.tool_assembler import ToolAssembler
    from src.tools.registry import ToolRegistry, register_all_tool_factories

    h = setup
    agent = AgentDefinition(agent_type="main", description="Main", prompt_template="main", tools=["*"])
    monkeypatch.setattr("src.agent.definition.get_agent_definition", lambda _agent_type: agent)
    registry = ToolRegistry(str(h.cwd / "tool-groups.json"))
    register_all_tool_factories(
        registry, mcp_client=SimpleNamespace(get_tools=lambda: []),
        session_manager=h.sessions, approval_manager=h.approvals,
    )
    assembler = ToolAssembler(h.sessions, registry)
    h.sessions.set_builders(None, assembler)
    before = RecordingModel()
    h.root.setup_graph(llm=before, tools=assembler.build("main", session=h.root, agent_definition=agent))

    models = SimpleNamespace(get_native_models=lambda: ["model-a"], get_default_model=lambda: "model-a")
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: models)
    rebound = RecordingModel()
    monkeypatch.setattr("src.core.llm_client.create_startup_llm", lambda **_kwargs: rebound)
    await h.root.async_save(force=True, strict=True)

    try:
        assert await h.sessions.unload_idle_sessions([h.root.session_id])
        assert h.root.session_id not in h.sessions.sessions
        assert await h.sessions.activate_main_session(h.root.session_id)
        restored = h.sessions.sessions[h.root.session_id]
        assert restored is not h.root and restored.workspace_path == h.root.workspace_path
        assert TERMINAL_TOOL_NAMES <= set(rebound.names)
        assert rebound.names == before.names

        await restored.async_save(force=True, strict=True)
        monkeypatch.setattr(config, "TERMINAL_ENABLED", False)
        assert await h.sessions.unload_idle_sessions([restored.session_id])
        assert await h.sessions.activate_main_session(restored.session_id)
        assert rebound.names == [name for name in before.names if name not in TERMINAL_TOOL_NAMES]
    finally:
        current = h.sessions.sessions.get(h.root.session_id)
        if current is not None:
            await current.stop_consumer()


async def _watch_output(watcher, until, *, kind="output"):
    output = bytearray()
    async with asyncio.timeout(3):
        while until not in output:
            frame = await watcher.next()
            if frame["type"] == kind:
                output.extend(base64.b64decode(frame["data"]))
    return bytes(output)


@pytest.mark.anyio
async def test_private_vim_controls_keep_output_and_terminal_read_working(setup, caplog):
    h = setup
    try:
        term = await h.create()
        watcher = term.watch(term.raw.end)
        samples = [
            (b"\x1b[>4;2m\x1b[?4;2m\x1b[?5n", "PRIMARY_OK"),
            (b"\x1b[?1049h\x1b[>4;2m\x1b[?4;2m\x1b[?2X", "ALTERNATE_OK"),
        ]
        for controls, marker in samples:
            await _until(term.is_idle)
            # Send the recorded Vim sequence and a legacy private variant
            # through a real shell. Split the marker across printf arguments
            # so the terminal's command echo cannot match it.
            escaped = "".join(f"\\{byte:03o}" for byte in controls)
            prefix, suffix = marker.split("_", 1)
            result = await h.call(
                "run", terminal_id=term.id, timeout_seconds=2,
                command=f"printf '{escaped}{prefix}_%s\\n' {suffix}",
            )
            assert result["ended"] == "exit" and result["exit_code"] == 0
            output = await _watch_output(watcher, marker.encode())
            assert controls in output
            screen = await h.call("read", terminal_id=term.id)
            assert marker in screen["output"]
        assert term.alternate_screen
        replay = await _watch_output(term.watch(None), b"ALTERNATE_OK", kind="snapshot")
        assert b"PRIMARY_OK" in replay and samples[1][0] in replay
        assert not [record for record in caplog.records if record.name == "src.terminal.session" and record.exc_info]
    finally:
        await h.manager.shutdown()


@pytest.mark.anyio
async def test_renderer_failure_retains_raw_output_text_and_command_boundaries(setup, monkeypatch, caplog):
    import pyte

    h = setup
    try:
        term = await h.create()
        watcher = term.watch(term.raw.end)
        assert (await h.call("read", terminal_id=term.id))["ok"]

        original = pyte.Stream.feed
        poisoned = set()

        def failing_feed(stream, data):
            if stream in poisoned or data in {"LOST_RENDER", "FAIL_AGAIN"}:
                poisoned.add(stream)
                raise RuntimeError("injected pyte failure")
            return original(stream, data)

        monkeypatch.setattr(pyte.Stream, "feed", failing_feed)
        position = term.write("", controller="agent")
        # Reproduce multiple render failures in the same PTY read. OSC
        # command markers and the raw subscriber are independent of pyte.
        term._consume(
            b"\x1b]133;C\x07\x1b[?1049hLOST_RENDER\x1b[0mVISIBLE_AGAIN\r\n"
            b"\x1b[0mFAIL_AGAIN\x1b[0mSTILL_VISIBLE\x1b]133;D;17\x07"
        )
        term._consume(b"\r\nNEXT_READ\r\n")
        output = await _watch_output(watcher, b"NEXT_READ")
        expected = (
            b"\x1b[?1049hLOST_RENDER\x1b[0mVISIBLE_AGAIN\r\n"
            b"\x1b[0mFAIL_AGAIN\x1b[0mSTILL_VISIBLE\r\nNEXT_READ\r\n"
        )
        assert output == expected and term.raw.read(position.offset) == expected
        boundary = await term.wait_boundary(position, timeout=0.5)
        assert boundary is not None and boundary.exit_code == 17
        assert term.alternate_screen and term.busy is False
        delta = await h.call("read", terminal_id=term.id, since_last_read=True)
        assert delta["output"] == "LOST_RENDERVISIBLE_AGAIN\nFAIL_AGAINSTILL_VISIBLE\nNEXT_READ\n"
        visible = await h.call("read", terminal_id=term.id)
        assert all(marker in visible["output"] for marker in ("VISIBLE_AGAIN", "STILL_VISIBLE", "NEXT_READ"))
        logs = [record for record in caplog.records if record.name == "src.terminal.session" and record.exc_info]
        assert len(logs) == 1
    finally:
        await h.manager.shutdown()


# Vim is optional on Linux. The recorded protocol cases above also run on
# hosts without the executable.
if _VIM := shutil.which("vim"):
    @pytest.mark.anyio
    async def test_real_vim_accepts_input_and_returns_to_the_shell(setup):
        h = setup
        try:
            term = await h.create()
            command = shlex.join([_VIM, "-Nu", "NONE", "-i", "NONE", "-n", "--", str(h.cwd / "x.txt")])
            run = await h.call("run", terminal_id=term.id, command=command, wait="none")
            assert run["ok"]
            await _until(lambda: term.alternate_screen and term.busy, timeout=3)
            assert await h.call("write", terminal_id=term.id, text="ihello") == {"ok": True}
            screen = await h.call("read", terminal_id=term.id, wait_ms=3000, pattern="hello")
            assert screen["ended"] == "pattern" and "hello" in screen["output"]
            await h.call("write", terminal_id=term.id, keys=["esc"])
            await _until(lambda: not any("-- INSERT --" in line for line in term.screen_lines()))
            await h.call("write", terminal_id=term.id, text=":q!", keys=["enter"])
            await _until(lambda: term.is_idle() and not term.alternate_screen)
        finally:
            await h.manager.shutdown()
