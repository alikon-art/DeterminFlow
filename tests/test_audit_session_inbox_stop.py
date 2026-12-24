"""Audit native inbox cancellation with a local scripted model and tool."""
from __future__ import annotations

import asyncio

from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from src import config
from src.agent.session import _persistence_manager
from tests.test_session_checkpoint import build_session


def test_stopping_native_consumer_settles_all_accepted_reply_waiters(monkeypatch, tmp_path):
    """Stop after one queued request enters a tool and another is waiting.

    Native _consume_loop leaves the active request's result_future pending on
    cancellation, and stop_consumer does not reject the remaining inbox. Both
    callers wait forever after the only consumer exits. Product locations:
    src/agent/session.py:923-942, 987-995 and 1285-1300.
    """
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    monkeypatch.setattr("src.session_index.sync.index_enabled", lambda: False)

    async def scenario():
        entered = asyncio.Event()

        async def block():
            entered.set()
            await asyncio.Future()

        tool = StructuredTool.from_function(coroutine=block, name="block", description="Local blocking fixture")
        session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[
            AIMessage(content="", tool_calls=[{"id": "waiting", "name": "block", "args": {}}]),
        ])
        session.start_consumer()
        active = asyncio.create_task(session.enqueue("active input", wait_reply=True))
        pending = None
        try:
            await asyncio.wait_for(entered.wait(), 1)
            pending = asyncio.create_task(session.enqueue("queued input", wait_reply=True))
            await asyncio.sleep(0)  # Let enqueue put its request before stopping.
            assert session.inbox.qsize() == 1
            await session.stop_consumer()
            await asyncio.sleep(0)  # Deliver any completed/cancelled reply futures.

            assert active.done() and pending.done(), (
                "stopping the only consumer must settle both active and queued reply waiters"
            )
        finally:
            tasks = [task for task in (active, pending) if task is not None]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await session.stop_consumer()
            _persistence_manager.unregister(session.session_id)

    asyncio.run(scenario())
