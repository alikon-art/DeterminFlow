"""A-12 supported entrypoints override an installed global uvloop policy."""
from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest
import uvicorn

from src.core.event_loop import create_standard_event_loop, log_running_event_loop
from src.core.process_groups import spawn_owned_process


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(params=["stdlib", "uvloop"])
def global_policy(request):
    original = asyncio.get_event_loop_policy()
    if request.param == "uvloop":
        policy = pytest.importorskip("uvloop").EventLoopPolicy()
    else:
        policy = asyncio.DefaultEventLoopPolicy()
    asyncio.set_event_loop_policy(policy)
    try:
        yield request.param
    finally:
        asyncio.set_event_loop_policy(original)


async def observe(entry, role="controller"):
    implementation = log_running_event_loop(role)
    assert implementation.startswith("asyncio.")
    assert type(asyncio.get_event_loop_policy()) is asyncio.DefaultEventLoopPolicy
    process = await spawn_owned_process(
        sys.executable, "-c",
        "import json,os; os.write(1,json.dumps(dict(pid=os.getpid(),pgid=getattr(os,'getpgrp',lambda:None)(),sid=getattr(os,'getsid',lambda _:None)(0))).encode())",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    output, errors = await process.communicate()
    identity = json.loads(output)
    assert identity["pid"] == process.pid
    if os.name != "nt":
        assert identity["pgid"] == process.pid
        assert identity["sid"] == os.getsid(0)
    assert process.returncode == 0 and errors == b""
    evidence = os.environ.get("A12_EVIDENCE_PATH")
    if evidence:
        with open(evidence, "a") as destination:
            destination.write(json.dumps({"case": "startup-loop", "entry": entry, "role": role,
                                          "platform": sys.platform, "implementation": implementation,
                                          "distinct_pgid": True, "same_sid": True}) + "\n")
    return implementation


def run_uvicorn_probe(arguments, entry):
    assert arguments["loop"] == "asyncio"
    config = uvicorn.Config(lambda *_args: None, loop=arguments["loop"])
    assert config.http == "auto"
    with asyncio.Runner(loop_factory=config.get_loop_factory()) as runner:
        return runner.run(observe(entry))


def test_development_entry_uses_standard_loop(global_policy, monkeypatch):
    import dotenv
    import subprocess
    observed = []
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *_args, **_kwargs: False)
    # The actual entry executes, but neither build commands nor a server start.
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: None)
    monkeypatch.setitem(sys.modules, "src.web_server", SimpleNamespace(app=object()))
    monkeypatch.setattr(uvicorn, "run", lambda *_args, **kwargs: observed.append(run_uvicorn_probe(kwargs, "run.py")))
    runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
    assert len(observed) == 1


def test_source_entry_binds_the_configured_host_and_only_starts_the_backend(global_policy, monkeypatch, capsys):
    import dotenv
    import subprocess
    from src import config

    def refuse(*_args, **_kwargs):
        raise AssertionError("the source entry must not start other programs")

    observed = []
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setitem(sys.modules, "src.web_server", SimpleNamespace(app=object()))
    # The local host check reads config.WEB_HOST, so the entry has to bind that value.
    monkeypatch.setattr(config, "WEB_HOST", "127.0.0.2")
    monkeypatch.setattr(uvicorn, "run", lambda *_args, **kwargs: observed.append(kwargs["host"]))
    runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
    assert observed == ["127.0.0.2"]
    assert "当前只启动本机接口，没有界面；界面随桌面安装包提供" in capsys.readouterr().out


def test_desktop_entry_uses_standard_loop(global_policy, monkeypatch, tmp_path):
    from desktop.python import entrypoint
    observed = []
    monkeypatch.setattr(entrypoint, "prepare_runtime", lambda *_args: None)
    monkeypatch.setitem(sys.modules, "src.web_server", SimpleNamespace(app=object()))
    monkeypatch.setattr(uvicorn, "run", lambda *_args, **kwargs: observed.append(run_uvicorn_probe(kwargs, "desktop")))
    assert entrypoint.main(["--port", "8020", "--user-data-dir", str(tmp_path)]) == 0
    assert len(observed) == 1


def test_executor_entry_ignores_global_policy(global_policy, monkeypatch):
    from src.workflow import executor_worker
    monkeypatch.setattr(executor_worker, "_run", lambda _args: observe("WorkflowExecutor", "workflow-executor"))
    assert executor_worker.main([
        "--socket-path", "/unused/a12.sock", "--executor-id", "test", "--executor-epoch", "test",
        "--parent-pid", str(os.getpid()), "--lease-path", "/unused/lease",
        "--event-socket-path", "/unused/events.sock",
    ]) == 0


@pytest.mark.parametrize("role", ["controller", "workflow-executor"])
def test_lifespan_logs_the_actual_running_implementation(global_policy, monkeypatch, caplog, role):
    import src.web_server as web_server
    class StopBeforeResources(Exception):
        pass
    class State:
        @property
        def extension_manager(self):
            raise StopBeforeResources
    monkeypatch.setattr(web_server, "setup_logging", lambda: None)
    monkeypatch.setattr(web_server, "ensure_dirs", lambda: None)
    monkeypatch.setenv("DETERMINFLOW_RUNTIME_ROLE", role)
    caplog.set_level(logging.INFO, logger="src.core.event_loop")
    async def scenario():
        with pytest.raises(StopBeforeResources):
            async with web_server.lifespan(SimpleNamespace(state=State())):
                pass
        implementation = type(asyncio.get_running_loop()).__module__
        assert implementation.startswith("asyncio.")
        assert any(f"runtime_event_loop role={role} implementation={implementation}." in record.getMessage()
                   for record in caplog.records)
        evidence = os.environ.get("A12_EVIDENCE_PATH")
        if evidence:
            with open(evidence, "a") as destination:
                destination.write(json.dumps({"case": "lifespan-loop-log", "role": role,
                                              "platform": sys.platform,
                                              "implementation": type(asyncio.get_running_loop()).__module__
                                              + "." + type(asyncio.get_running_loop()).__qualname__}) + "\n")
    with asyncio.Runner(loop_factory=create_standard_event_loop) as runner:
        runner.run(scenario())
