"""Managed native awaits and one deadline per tool call, with real threads."""
from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

import src.config as config
from src.core.tool_execution import ToolExecutionTimeout
from src.core.tool_timeout_config import parse_sync_tool_timeouts
from tests.test_checkpoint_stop import eventually
from tests.test_session_checkpoint import build_session, install_saver, native_saver
from tests.test_tool_input_recovery import ScriptedModel


class BlockingModel(ScriptedModel):
    started: Any
    cancelling: Any
    release: Any

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelling.set()
            await self.release.wait()
            raise
        if False:
            yield None


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("operation", ["model", "tool"])
def test_native_async_cleanup_is_owned_after_repeated_outer_cancel(monkeypatch, tmp_path, backend, operation):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            started, cancelling, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
            completions = []

            async def clean_tool():
                from src.session.context import get_session_context
                callback = get_session_context().get("on_node_complete")
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelling.set()
                    await release.wait()
                    if callback:
                        callback("late completion")

            tool = StructuredTool.from_function(coroutine=clean_tool, name="clean_tool", description="Fake async cleanup")
            session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[AIMessage(content="", tool_calls=[
                {"id": "cleanup-id", "name": "clean_tool", "args": {}},
            ])])
            session._on_node_complete = lambda *args: completions.append(args)
            if operation == "model":
                session.setup_graph(BlockingModel(responses=[], started=started, cancelling=cancelling, release=release), [])
            events = []

            async def callback(event):
                events.append(event)

            running = asyncio.create_task(session.send_message("original", callback))
            try:
                await asyncio.wait_for(started.wait(), 5)
                await session.stop_checkpoint()
                await asyncio.wait_for(cancelling.wait(), 5)
                await eventually(lambda: any(item["type"] == "stream_end" for item in events))
                running.cancel()
                await asyncio.sleep(.01)
                running.cancel()
                await session.stop_checkpoint()
                assert session.invocation_active and session._invoke_lock.locked() and not running.done()
                status = await asyncio.wait_for(session.checkpoint_status(), .2)
                assert status["control_state"] == "stopping"
                assert [item["name"] for item in status["active_tools"]] == (["clean_tool"] if operation == "tool" else [])
            finally:
                release.set()
                await asyncio.gather(running, return_exceptions=True)
            assert completions == []
            assert (await session.checkpoint_status())["control_state"] == "stopped"
            assert [event["outcome"] for event in events if event["type"] == "stream_end"] == ["cancelled"]
            snapshot = await session._checkpoint_snapshot()
            assert snapshot.next == (("tools",) if operation == "tool" else ("llm",))
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("entry_delay", [0, .05])
def test_core_io_stages_share_tool_deadline_and_keep_injected_identity(monkeypatch, tmp_path, backend, entry_delay):
    import time
    from types import SimpleNamespace
    import src.core.tool_execution as execution_module
    from src.tools.coding_tools import _run_io
    from src.session.context import get_session_context

    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_SECONDS", 60)
            timeout = 10
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_OVERRIDES", {"two_stages": timeout})
            elapsed = [0.0]
            monotonic = execution_module.time.monotonic
            clock = SimpleNamespace(monotonic=lambda:
                (get_session_context().get("tool_started_at") or monotonic()) + elapsed[0])
            # Rebase only this module's clock to the real injected start time;
            # asyncio keeps its real clock and the first executor has headroom.
            monkeypatch.setattr(execution_module, "time", clock)
            assert time.monotonic is monotonic
            observed, second_dispatch = [], []

            def first():
                context = get_session_context()
                observed.append((context["tool_call_id"], context["tool_name"], context["tool_timeout_seconds"]))

            async def two_stages():
                await asyncio.sleep(entry_delay)
                await _run_io(first)
                elapsed[0] += timeout + 1
                await _run_io(lambda: second_dispatch.append(True))
                return "must not complete"

            tool = StructuredTool.from_function(coroutine=two_stages, name="two_stages", description="Fake staged I/O")
            session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[AIMessage(content="", tool_calls=[
                {"id": "same-deadline", "name": "two_stages", "args": {}},
            ])])
            with pytest.raises(ToolExecutionTimeout):
                await session.send_message("original")
            assert observed == [("same-deadline", "two_stages", timeout)]
            assert elapsed == [11.0]  # The first wait completed before expiry.
            assert second_dispatch == []
            assert (await session.checkpoint_status())["control_state"] == "stopped"
            assert session.checkpoint_recovery_info(await session._checkpoint_snapshot())["unknown_tool_calls"] == [
                {"name": "two_stages", "tool_call_id": "same-deadline"},
            ]
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_stop_reuses_successful_sibling_pending_write(monkeypatch, tmp_path, backend):
    import threading

    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            started, release = threading.Event(), threading.Event()
            good_calls, late_calls = [], []

            def good():
                good_calls.append(True)
                return "durable good"

            def late():
                late_calls.append(True)
                started.set()
                assert release.wait(5)
                return "late unknown"

            tools = [StructuredTool.from_function(func=good, name="good", description="Fake success"),
                     StructuredTool.from_function(func=late, name="late", description="Fake slow effect")]
            session = build_session(monkeypatch, tmp_path, tools=tools, responses=[AIMessage(content="", tool_calls=[
                {"id": "persisted-sibling", "name": "good", "args": {}},
                {"id": "unknown-sibling", "name": "late", "args": {}},
            ])])
            running = asyncio.create_task(session.send_message("original"))
            try:
                await eventually(started.is_set)
                async with asyncio.timeout(5):
                    while True:
                        checkpoint = await saver.aget_tuple(session._checkpoint_config())
                        if any(channel == "messages" for _task, channel, _value in checkpoint.pending_writes):
                            break
                        await asyncio.sleep(.005)
                await session.stop_checkpoint()
            finally:
                release.set()
                await asyncio.gather(running, return_exceptions=True)
            assert session.checkpoint_recovery_info(await session._checkpoint_snapshot())["unknown_tool_calls"] == [
                {"name": "late", "tool_call_id": "unknown-sibling"},
            ]
            session.setup_graph(ScriptedModel(responses=[AIMessage(content="continued")]), tools)
            assert await session.resume_checkpoint() == "continued"
            assert good_calls == [True] and late_calls == [True, True]
    asyncio.run(scenario())


def test_sync_timeout_default_and_override_validation():
    assert parse_sync_tool_timeouts() == (60, {})
    assert parse_sync_tool_timeouts("12", '{"read_file": 5}') == (12, {"read_file": 5})
    for value in [True, 0, -1, "nan", "inf", "bad"]:
        with pytest.raises(ValueError):
            parse_sync_tool_timeouts(value)
    for value in ['[]', '{"read_file": 0}', {"": 3}, {"tool": False}, {"x": float("inf")}]:
        with pytest.raises(ValueError):
            parse_sync_tool_timeouts(60, value)


def test_checkpoint_off_preserves_sync_execution_without_new_timeout(monkeypatch, tmp_path):
    import time
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_SECONDS", .001)

    def ordinary():
        time.sleep(.02)
        return "legacy result"

    tool = StructuredTool.from_function(func=ordinary, name="ordinary", description="Legacy sync")
    session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[AIMessage(content="", tool_calls=[
        {"id": "legacy", "name": "ordinary", "args": {}},
    ]), AIMessage(content="done")])

    async def scenario():
        assert await session.send_message("original") == "done"
        assert session._checkpoint_run is None and session.session_checkpoint is None
        assert (await session.checkpoint_status())["checkpoint_enabled"] is False
        assert (await session.stop_checkpoint())["control_state"] == "idle"
        assert session._abort_requested is True
    asyncio.run(scenario())
