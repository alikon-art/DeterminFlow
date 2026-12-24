"""Completed work must let its queued ownership cleanup run before drain exits."""
from __future__ import annotations

import asyncio

import pytest

from src.agent.session_stop import CheckpointRun


@pytest.mark.parametrize("kind,reason", [("sync_work", "user_stop"), ("async_work", None)])
def test_drain_yields_to_completed_work_callbacks(monkeypatch, kind, reason):
    async def scenario():
        run = CheckpointRun()
        if reason:
            run.stopping(reason)
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        registry = getattr(run, kind)
        registry[future] = object()
        future.add_done_callback(lambda done: registry.pop(done))
        future.set_result(None)
        native_gather = asyncio.gather
        completed_gathers = 0

        def eager_gather(*futures, return_exceptions=False):
            nonlocal completed_gathers
            if futures and all(item.done() for item in futures):
                # Python 3.12 gather completes synchronously in this case.
                # Model that fast path on 3.11 too, with a bounded failure
                # instead of letting the old drain starve the loop forever.
                completed_gathers += 1
                assert completed_gathers == 1, "drain starved queued work cleanup"
                result = loop.create_future()
                result.set_result([item.result() for item in futures])
                return result
            return native_gather(*futures, return_exceptions=return_exceptions)

        monkeypatch.setattr(asyncio, "gather", eager_gather)
        await run.drain()
        assert not run.pending
        assert run.control_state == ("stopped" if reason else "idle")

    asyncio.run(scenario())
