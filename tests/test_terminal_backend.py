from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import re
import shlex
import sys
from threading import Event, Thread
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src import config
from src.agent import session as session_module
from src.agent import session_lifecycle
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.core.process_groups import process_identity
from src.terminal import manager as manager_module
from src.terminal.manager import RootSession, TerminalManager
from src.terminal.session import RAW_LIMIT, TerminalError
from src.web import terminal_routes
from src.web.event_bus import event_bus


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TERMINAL_ENABLED", True)
    monkeypatch.delenv("DETERMINFLOW_RUNTIME_ROLE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ZDOTDIR", str(tmp_path))
    monkeypatch.setenv("SHELL", "/bin/bash")
    monkeypatch.setenv("BASH_SILENCE_DEPRECATION_MESSAGE", "1")
    monkeypatch.setattr(config, "CODING_PATH_SANDBOX_ENABLED", False)
    for module in (session_module, session_lifecycle):
        monkeypatch.setattr(module, "SESSIONS_DIR", tmp_path / "sessions")
    manager = TerminalManager()
    monkeypatch.setattr(manager_module, "terminal_manager", manager)
    monkeypatch.setattr(terminal_routes, "terminal_manager", manager)
    return manager, tmp_path


async def _until(terminal, predicate, *, timeout=3):
    async with asyncio.timeout(timeout):
        while not predicate():
            await terminal.wait_progress(min(0.025, timeout))


async def _command(manager, term, command):
    await _until(term, term.is_idle)
    position = manager.begin_command(term.root_session_id, term.id, command)
    try:
        boundary = await manager.wait_boundary(term.root_session_id, term.id, position, timeout=3)
        assert boundary is not None
        return boundary, term.read_text(offset=position.text_offset).text
    finally:
        manager.release_command(term.root_session_id, term.id, position)


def test_shell_boundaries_controlling_tty_and_interrupt(setup, monkeypatch):
    _manager, home = setup
    shells = ["/bin/bash", "/bin/zsh"] if sys.platform == "darwin" else ["/bin/bash"]
    for shell in shells:
        with monkeypatch.context() as shell_env:
            _exercise_shell(TerminalManager(), home, shell_env, shell)


def _exercise_shell(manager, home, monkeypatch, shell):
    monkeypatch.setenv("SHELL", shell)
    if shell.endswith("zsh"):
        dotdir = home / "custom dotfiles"
        dotdir.mkdir()
        monkeypatch.setenv("ZDOTDIR", str(dotdir))
        for filename in (".zshenv", ".zprofile", ".zshrc", ".zlogin"):
            (dotdir / filename).write_text(
                f'[[ "$ZDOTDIR" == {shlex.quote(str(dotdir))} ]] || return\n'
                f"printf 'LOADED:{filename}\\n'\n"
                + ("precmd() { :; }\n" if filename == ".zshrc" else ""),
            )
    else:
        (home / ".bash_profile").write_text("shopt -q login_shell && printf 'LOADED:profile\\n'\n")
        (home / ".bashrc").write_text(
            """PROMPT_COMMAND='printf "USER_PROMPT\\n"'
__old_debug() {
    case "$1" in
        'false') printf 'USER_DEBUG\n' ;;
    esac
}
trap '__old_debug "$BASH_COMMAND"' DEBUG
"""
        )

    async def scenario():
        try:
            term = await manager.create(RootSession("root", str(home)))
            assert term.ready and term.boundaries and term.is_idle()
            assert term.current_cwd == str(home.resolve())
            startup = term.read_text().text
            if shell.endswith("zsh"):
                for filename in (".zshenv", ".zprofile", ".zshrc", ".zlogin"):
                    assert startup.count(f"LOADED:{filename}") == 1
            else:
                assert "LOADED:profile" in startup and "USER_PROMPT" in startup

            pid = term.pid
            position = manager.begin_command(
                "root", term.id, """: </dev/tty && printf 'PTY_%s\\n' READY && sleep 4""",
            )
            start = await manager.wait_boundary("root", term.id, position, phase="start", timeout=2)
            assert start is not None and start.start_text_offset is not None
            await _until(term, lambda: (
                "PTY_READY\n" in term.read_text(offset=start.start_text_offset).text
                and term.foreground_group() not in (None, pid)
            ), timeout=2)
            assert term.busy is True
            assert manager.interrupt("root", term.id, position=position)
            ended = await manager.wait_boundary("root", term.id, position, timeout=2)
            assert ended is not None and ended.exit_code == 130
            manager.release_command("root", term.id, position)

            boundary, output = await _command(manager, term, "false")
            assert boundary.exit_code == 1 and term.pid == pid
            if shell.endswith("bash"):
                assert "USER_DEBUG" in output
            boundary, output = await _command(manager, term, ")")
            assert boundary.start_text_offset is None and boundary.exit_code != 0
            assert "parse error" in output or "syntax error" in output
        finally:
            await manager.shutdown()

    # This represents the controller's active file-watcher thread at spawn.
    stop = Event()
    thread = Thread(target=stop.wait)
    thread.start()
    try:
        asyncio.run(scenario())
    finally:
        stop.set()
        thread.join()


def test_startup_waits_for_first_prompt_after_ready(setup, monkeypatch):
    manager, home = setup
    (home / ".bashrc").write_text(
        """PROMPT_COMMAND='if [ -z "${DELAYED_PROMPT-}" ]; then DELAYED_PROMPT=1; sleep 0.65; fi'
"""
    )

    async def scenario():
        try:
            creating = asyncio.create_task(manager.create(RootSession("root", str(home))))
            async with asyncio.timeout(2):
                while not manager.list("root"):
                    await asyncio.sleep(0)
                term = manager.list("root")[0]
                await _until(term, lambda: term.boundaries)
                assert not term.ready and not creating.done()
                created = await creating
            assert created is term and term.is_idle()
            boundary, _ = await _command(manager, term, "true")
            assert boundary.exit_code == 0
            monkeypatch.setenv("SHELL", "/bin/sh")
            basic = await manager.create(RootSession("root", str(home)))
            assert basic.ready and basic.boundaries is False and basic.busy is None
            manager.write("root", basic.id, "printf 'PLAIN_%s\\n' OK\r", controller="user")
            await _until(basic, lambda: "PLAIN_OK" in basic.read_text().text)
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_slow_viewer_resyncs_large_snapshot_then_receives_incremental_output(setup):
    manager, home = setup

    async def scenario():
        try:
            term = await manager.create(RootSession("root", str(home)))
            watcher = term.watch(None)
            first = await watcher.next()
            assert first["type"] == "snapshot" and first["reset"]
            assert base64.b64decode(first["data"]) == term.raw.read(0)
            interpreter = shlex.quote(sys.executable)
            program = (
                r"import sys; sys.stdout.buffer.write(b'\x1b]52;' + b'A'*1200000 + "
                r"b'\aPREFIX\n\x1b]52;' + b'B'*1150000 + b'\aANCHOR\n')"
            )
            boundary, _ = await _command(manager, term, f"{interpreter} -c {shlex.quote(program)}")
            assert boundary.exit_code == 0 and term.raw.start > 0 and term.raw.limit == RAW_LIMIT
            cutoff = term.raw.end
            chunks = []
            async with asyncio.timeout(3):
                assert (await watcher.next())["type"] == "status"
                while True:
                    frame = await watcher.next()
                    assert frame["type"] == "snapshot" and frame["reset"] is (not chunks)
                    chunks.append(base64.b64decode(frame["data"]))
                    if len(chunks) == 1:
                        await _command(manager, term, "printf 'INCREMENT_%s\\n' OK")
                    if frame["offset"] == cutoff:
                        break
                assert len(chunks) > 1
                replay = b"".join(chunks)
                assert replay.startswith(b"\x1b]52;") and b"\aANCHOR" in replay
                assert b"PREFIX" not in replay and b"INCREMENT_OK" not in replay
                # An old reconnect has the same resync semantics.
                reset = await term.watch(0).next()
                assert reset["type"] == "snapshot" and reset["reset"]
                delta = []
                cursor = cutoff
                while cursor < term.raw.end:
                    frame = await watcher.next()
                    if frame["type"] == "output":
                        chunk = base64.b64decode(frame["data"])
                        cursor += len(chunk)
                        assert frame["offset"] == cursor
                        delta.append(chunk)
                assert b"INCREMENT_OK" in b"".join(delta)
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def _sessions(home, *definitions):
    sessions = SessionManager()
    for sid, kind, parent in definitions:
        session = AgentSession(session_id=sid, session_type=kind, parent_id=parent)
        session.workspace_path = str(home)
        sessions.register_runtime_session(session)
    return sessions


@asynccontextmanager
async def _test_lifespan(_app):
    try:
        yield
    finally:
        await terminal_routes.terminal_manager.shutdown()


def _client(sessions):
    from src.web_server import create_app

    app = create_app()
    app.state.session_manager = sessions
    app.router.lifespan_context = _test_lifespan
    return TestClient(app)


def _receive(ws, match):
    for _ in range(40):
        frame = ws.receive_json()
        if match(frame):
            return frame
    pytest.fail("Expected terminal frame was not delivered")


def test_rest_ws_replay_resize_restart_and_close(setup):
    manager, home = setup
    work = home / "work dir"
    work.mkdir()
    sessions = _sessions(home, ("root", "main", None), ("child", "sub", "root"), ("other", "main", None))
    sessions.sessions["child"].workspace_path = str(work)
    base = "/api/sessions/child/terminals"
    with _client(sessions) as client, client.websocket_connect("/ws/events") as events:
        assert client.get("/api/config").json()["config"]["TERMINAL_ENABLED"] is True
        assert client.post(base, json={"cwd": "missing"}).status_code == 400
        term = client.post(base, json={"cols": 90, "rows": 20}).json()["terminal"]
        assert term["cwd"] == str(home.resolve()) and term["root_session_id"] == "root"
        change = _receive(events, lambda f: f["type"] == "terminal_changed")
        assert change == {"type": "terminal_changed", "root_session_id": "root"}
        # Wait for the existing Events handler to process the disconnect
        # before TestClient cancels its enclosing scope.
        events.close()

        async def unsubscribed():
            async with asyncio.timeout(2):
                while event_bus.get_stats()["connected_clients"].get("events"):
                    await asyncio.sleep(0)

        client.portal.call(unsubscribed)
        endpoint = f'{base}/{term["id"]}'
        root_base = "/api/sessions/root/terminals"
        assert client.get(root_base).json()["terminals"] == [term]
        assert client.post(endpoint + "/restart").status_code == 409
        assert client.patch(endpoint, json={"name": "shell"}).json()["terminal"]["name"] == "shell"
        assert client.delete(f'/api/sessions/other/terminals/{term["id"]}').status_code == 404
        socket = f'/ws/terminal/{term["id"]}'
        with client.websocket_connect(socket + "?session_id=other") as ws:
            with pytest.raises(WebSocketDisconnect) as wrong_owner:
                ws.receive_json()
            assert wrong_owner.value.code == 4404
        with client.websocket_connect(socket + "?session_id=child") as ws:
            initial = ws.receive_json()
            assert initial["type"] == "snapshot" and initial["reset"] is True
            ws.send_json({"type": "ping"})
            _receive(ws, lambda f: f["type"] == "pong")
            ws.send_json({"type": "resize", "cols": 97, "rows": 28})
            resized = _receive(ws, lambda f: f["type"] == "status" and f["terminal"]["cols"] == 97)
            assert resized["terminal"]["rows"] == 28
            ws.send_json({"type": "input", "data": "stty size; printf 'LIVE_%s\\n' OK\r"})
            streamed = b""
            while b"LIVE_OK" not in streamed:
                output = _receive(ws, lambda f: f["type"] == "output")
                streamed += base64.b64decode(output["data"])
            assert b"28 97" in streamed
            offset = output["offset"]

        # Closing a watcher leaves the same PTY running and eligible for replay.
        live = manager.get("root", term["id"])
        client.portal.call(_until, live, lambda: live.is_idle())
        client.portal.call(_command, manager, live, "printf '\\033[?1049hALT_%s\\n' OK")
        assert live.alternate_screen
        assert any("ALT_OK" in line for line in live.screen_lines())
        client.portal.call(_command, manager, live, "printf '\\033[?1049l'")
        assert not live.alternate_screen
        assert all("ALT_OK" not in line for line in live.screen_lines())
        with client.websocket_connect(socket + f"?session_id=root&since={offset}") as ws:
            replay = ws.receive_json()
            assert replay["type"] == "output" and replay["offset"] > offset
            ws.send_json({"type": "input", "data": "exit 7\r"})
            exited = _receive(ws, lambda f: f["type"] == "exit")
            assert exited == {"type": "exit", "exit_code": 7, "generation": 1}
            assert client.post(endpoint + "/restart").json()["terminal"]["generation"] == 2
            _receive(ws, lambda f: f["type"] == "status" and f["terminal"]["generation"] == 2)
            assert client.delete(endpoint).json() == {"ok": True}
            assert _receive(ws, lambda f: f["type"] == "exit")["generation"] == 2
            with pytest.raises(WebSocketDisconnect) as closed:
                ws.receive_json()
            assert closed.value.code == 4404
        relative = client.post(base, json={"cwd": "work dir"}).json()["terminal"]
        assert relative["cwd"] == str(work.resolve())


def test_a_draft_project_terminal_continues_in_the_session_it_becomes(setup, monkeypatch):
    import src.projects.store as store_module

    manager, home = setup
    store = store_module.ProjectStore(home / "data")
    monkeypatch.setattr(store_module, "_store", store)
    folder = home / "proj"
    folder.mkdir()
    project = store.add(str(folder))
    sessions = _sessions(home, ("new", "main", None), ("other", "main", None))

    async def create_main_session(**_kwargs):
        return {"success": True, "session_id": "new"}

    monkeypatch.setattr(sessions, "create_main_session", create_main_session)
    scope = f"project:{project.id}"
    base = f"/api/sessions/{scope}/terminals"
    with _client(sessions) as client:
        assert client.get("/api/sessions/project:missing/terminals").status_code == 404
        term = client.post(base).json()["terminal"]
        assert term["cwd"] == str(folder.resolve()) and term["root_session_id"] == scope
        pid = manager.get(scope, term["id"]).pid
        socket = f'/ws/terminal/{term["id"]}?session_id='
        with client.websocket_connect(socket + scope) as ws:
            _receive(ws, lambda f: f["type"] == "snapshot")
            # Another client creating a session in the project leaves the draft's terminals alone.
            client.post("/api/sessions/main/new", json={"project_id": project.id})
            assert client.get(base).json()["terminals"]
            client.post("/api/sessions/main/new", json={"project_id": project.id, "take_project_terminals": True})
            # The page is still on the draft for a moment: what is typed there is not lost.
            ws.send_json({"type": "input", "data": "printf 'KEPT_%s\\n' OK\r"})
            streamed = b""
            while b"KEPT_OK" not in streamed:
                streamed += base64.b64decode(_receive(ws, lambda f: f["type"] == "output")["data"])
        assert client.get(base).json()["terminals"] == []
        listed = client.get("/api/sessions/new/terminals").json()["terminals"]
        assert [(item["id"], item["root_session_id"]) for item in listed] == [(term["id"], "new")]
        assert manager.get("new", term["id"]).pid == pid
        for stranger in (scope, "other"):
            with client.websocket_connect(socket + stranger) as ws:
                with pytest.raises(WebSocketDisconnect) as rejected:
                    ws.receive_json()
                assert rejected.value.code == 4404

        left = client.post(base).json()["terminal"]
        left_pid = manager.get(scope, left["id"]).pid
        assert client.delete(f"/api/projects/{project.id}").status_code == 200
        assert process_identity(left_pid) is None and process_identity(pid) is not None


def test_feature_gate_and_ineligible_root_reject_both_transports(setup, monkeypatch):
    _, home = setup
    sessions = _sessions(
        home, ("root", "main", None), ("child", "sub", "root"),
        ("wf", "main", None), ("wf-child", "sub", "wf"), ("cron", "main", None),
        ("history", "main", None),
    )
    sessions.sessions["wf"].runtime_scope = "workflow"
    sessions.sessions["cron"]._checkpoint_kind = "cron"
    sessions.sessions["history"].lifecycle_profile = "historical_conversation"
    with _client(sessions) as client:
        for session_id in ("wf-child", "cron", "history"):
            assert client.get(f"/api/sessions/{session_id}/terminals").status_code == 404
        for enabled, role, platform in (
            (False, "controller", sys.platform),
            (True, "workflow-executor", sys.platform),
            (True, "controller", "win32"),
        ):
            monkeypatch.setattr(config, "TERMINAL_ENABLED", enabled)
            monkeypatch.setenv("DETERMINFLOW_RUNTIME_ROLE", role)
            monkeypatch.setattr(config, "sys", SimpleNamespace(platform=platform, modules=sys.modules))
            assert client.get("/api/config").json()["config"]["TERMINAL_ENABLED"] is False
            assert client.post("/api/sessions/child/terminals").status_code == 404
            with client.websocket_connect("/ws/terminal/t_missing?session_id=child") as ws:
                with pytest.raises(WebSocketDisconnect) as rejected:
                    ws.receive_json()
                assert rejected.value.code == 4404


def test_terminal_caps_and_shutdown_reap_shells(setup):
    manager, home = setup

    async def scenario():
        roots = [RootSession(str(i), str(home)) for i in range(5)]
        try:
            terms = await asyncio.gather(*(manager.create(roots[0]) for _ in range(8)))
            with pytest.raises(TerminalError) as tree_limit:
                await manager.create(roots[0])
            assert tree_limit.value.status == 409
            terms += await asyncio.gather(*(
                manager.create(root) for root in roots[1:4] for _ in range(8)
            ))
            with pytest.raises(TerminalError) as process_limit:
                await manager.create(roots[4])
            assert process_limit.value.status == 409
            pids = [term.pid for term in terms]
        finally:
            await manager.shutdown()
        assert all(not manager.list(root.id) for root in roots)
        assert all(pid is not None and process_identity(pid) is None for pid in pids)

    asyncio.run(scenario())


def test_root_deletion_reaps_process_tree_and_retention_protects_live_terminals(setup, monkeypatch):
    manager, home = setup
    sessions = _sessions(
        home, ("root", "sub", None), ("child", "sub", "root"), ("active-child", "sub", "root"),
    )

    async def scenario():
        try:
            root = manager.resolve_root(sessions, "child")
            term = await manager.create(root)
            assert sessions.storage_blocker(["child"]) == "terminal_running"
            assert not await sessions.unload_idle_sessions(["root", "child"])
            assert (await sessions.delete_session("child"))["success"]
            assert term.running

            # A disowned child holds the slave open and is not covered by
            # killing the shell's group or waiting for that shell alone.
            _, output = await _command(
                manager, term, """sh -c 'trap "" HUP; printf "CHILD_%s\\n" READY; exec sleep 4' & disown; :""",
            )
            child_pid = int(re.search(r"\[1\] (\d+)\n", output).group(1))
            pid = term.pid
            await _until(term, lambda: "CHILD_READY" in term.read_text().text)
            process = process_identity(child_pid)
            assert process is not None and process.session_id == pid and process.group_id != pid
            entered = asyncio.Event()
            resume = asyncio.Event()
            original = sessions.sessions["root"].stop_consumer

            async def delayed_stop():
                entered.set()
                await resume.wait()
                await original()

            monkeypatch.setattr(sessions.sessions["root"], "stop_consumer", delayed_stop)
            active_child = asyncio.create_task(asyncio.Event().wait())
            sessions._sub_tasks["active-child"] = active_child
            deleting = asyncio.create_task(sessions.delete_session("root"))
            try:
                await asyncio.wait_for(entered.wait(), 2)
                with pytest.raises(TerminalError) as blocked:
                    await manager.create(root)
                assert blocked.value.status == 409
                with pytest.raises(TerminalError) as restarting:
                    await manager.restart("root", term.id)
                assert restarting.value.status == 409
            finally:
                resume.set()
                result = await deleting
            assert result["success"] and not manager.list("root")
            assert active_child.cancelled() and sessions.get_session("active-child") is not None
            assert process_identity(pid) is None
            child = process_identity(child_pid)
            assert child is None or child.zombie
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_retention_forget_drops_exited_root_terminal(setup):
    manager, home = setup
    sessions = _sessions(home, ("root", "main", None))

    async def scenario():
        try:
            term = await manager.create(manager.resolve_root(sessions, "root"))
            term.write("exit\r", controller="user")
            await _until(term, lambda: not term.running)
            assert sessions.storage_blocker(["root"]) is None
            assert await sessions.unload_idle_sessions(["root"])
            sessions.forget_removed_sessions(["root"])
            assert not manager.list("root")
        finally:
            await manager.shutdown()

    asyncio.run(scenario())
