"""Unresolved external waits and finished tools survive history reads and native resume."""
from __future__ import annotations

import asyncio
import json

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import StructuredTool

from src.agent.session import AgentSession
from src.core.tool_resolution import pending_tool_resolution
from tests.test_session_checkpoint import build_session, install_saver, native_saver, no_op
from tests.test_tool_input_recovery import ScriptedModel


# Both live and cold sessions keep the wait unresolved, with native history
# read from the store.
@pytest.mark.parametrize("backend,cold", [('sqlite', True), ('sqlite', False)])
def test_native_approval_stays_pending_after_history_projection(monkeypatch, tmp_path, backend, cold):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            calls = []

            async def approve():
                calls.append("approval-request")
                return pending_tool_resolution(tool_call_id="approve-1", name="approve", metadata={"action_id": "action-1"})

            tool = StructuredTool.from_function(coroutine=approve, name="approve", description="Request approval")
            session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[
                AIMessage(content="", tool_calls=[{"id": "approve-1", "name": "approve", "args": {}}]),
                AIMessage(content="approval complete"),
            ])
            await session.send_message("create", max_rounds=4)
            turn = session.session_checkpoint["turn_id"]
            offsets = (session.session_checkpoint["record_offset"], session.session_checkpoint["message_offset"])
            if cold:
                session = AgentSession.load(session.session_id)
                session._check_and_compress_messages = no_op
                session.setup_graph(ScriptedModel(responses=[AIMessage(content="approval complete")]), [tool])
            await session.refresh_checkpoint_projection()
            assert not [entry for entry in session.record if entry["type"] == "tool"]
            assert not [message for message in session.lc_messages if isinstance(message, ToolMessage)]
            assert set(session.pending_tool_resolutions) == {"approve-1"}
            assert session.status == "awaiting_tool_resolution"
            assert session.session_checkpoint["turn_id"] == turn
            assert (session.session_checkpoint["record_offset"], session.session_checkpoint["message_offset"]) == offsets
            assert calls == ["approval-request"]

    asyncio.run(scenario())


class _FailOnceModel(ScriptedModel):
    attempts: int = 0
    fail_attempt: int
    failure_mode: str = "error"
    started: asyncio.Event | None = None
    stopped: asyncio.Event | None = None

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        self.received_messages.append(list(messages))
        self.attempts += 1
        if self.attempts == self.fail_attempt:
            try:
                yield ChatGenerationChunk(message=AIMessageChunk(content="incomplete stream"))
                if self.failure_mode == "cancel":
                    self.started.set()
                    await asyncio.Event().wait()
                raise RuntimeError("synthetic stream interrupted")
            finally:
                if self.stopped:
                    self.stopped.set()
        response = self._next(kwargs)
        yield ChatGenerationChunk(message=AIMessageChunk(
            content=response.content,
            usage_metadata={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
            tool_call_chunks=[
                {"id": call["id"], "name": call["name"], "index": index, "args": json.dumps(call["args"])}
                for index, call in enumerate(response.tool_calls)
            ],
        ))


# Exercise failure and cancellation both with and without a completed
# downstream tool.
@pytest.mark.parametrize("backend,downstream_tool,failure_mode", [
    ('sqlite', False, 'error'),
    ('sqlite', True, 'cancel'),
    ('sqlite', True, 'error'),
    ('sqlite', False, 'cancel'),
])
def test_tool_then_model_failure_continues_native_turn_without_repeating_tools_or_usage(
    monkeypatch, tmp_path, backend, downstream_tool, failure_mode,
):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            calls = []

            async def prepare():
                calls.append("prepare")
                return "prepared"

            async def write():
                calls.append("write")
                return "durable write receipt"

            tools = [
                StructuredTool.from_function(coroutine=prepare, name="prepare", description="Prepare once"),
                StructuredTool.from_function(coroutine=write, name="write", description="Write once"),
            ]
            responses = [AIMessage(content="", tool_calls=[{"id": "prepare-1", "name": "prepare", "args": {}}])]
            if downstream_tool:
                responses.append(AIMessage(content="", tool_calls=[{"id": "write-1", "name": "write", "args": {}}]))
            responses.append(AIMessage(content="recovered final answer"))
            model = _FailOnceModel(responses=responses, fail_attempt=3 if downstream_tool else 2,
                                   failure_mode=failure_mode, started=asyncio.Event(), stopped=asyncio.Event())
            session = build_session(monkeypatch, tmp_path)
            session.setup_graph(model, tools)
            events = []

            async def callback(event):
                events.append(event)

            if failure_mode == "error":
                from src.core.model_step_retry import ModelStepRetryPolicy, override_model_retry_runtime
                with override_model_retry_runtime(policy=ModelStepRetryPolicy(budget_seconds=0)):
                    with pytest.raises(RuntimeError, match="synthetic stream interrupted"):
                        await session.send_message("create", callback, max_rounds=6)
            else:
                running = asyncio.create_task(session.send_message("create", callback, max_rounds=6))
                await asyncio.wait_for(model.started.wait(), 3)
                running.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await running
                assert model.stopped.is_set() and not session._checkpoint_run.pending
            assert [event["outcome"] for event in events if event["type"] == "stream_end"] == [
                "failed" if failure_mode == "error" else "cancelled",
            ]
            turn = session.session_checkpoint["turn_id"]
            offsets = (session.session_checkpoint["record_offset"], session.session_checkpoint["message_offset"])
            before_usage = session.get_token_usage_calls()
            assert len(before_usage) == model.fail_attempt
            assert len({row["call_id"] for row in before_usage}) == len(before_usage)
            await session.async_save(force=True, strict=True)
            session = AgentSession.load(session.session_id)
            await session.refresh_checkpoint_projection()
            await session.refresh_checkpoint_projection()
            assert session.get_token_usage_calls() == before_usage
            assert (await session._checkpoint_snapshot()).next == ("llm",)
            session._check_and_compress_messages = no_op
            session.setup_graph(model, tools)
            events.clear()
            assert await session.resume_checkpoint(callback) == "recovered final answer"
            assert [event["outcome"] for event in events if event["type"] == "stream_end"] == ["completed"]
            assert session.session_checkpoint["turn_id"] == turn
            assert (session.session_checkpoint["record_offset"], session.session_checkpoint["message_offset"]) == offsets
            assert calls == (["prepare", "write"] if downstream_tool else ["prepare"])
            usage = session.get_token_usage_calls()
            assert len(usage) == model.fail_attempt + 1
            assert len({row["call_id"] for row in usage}) == len(usage)
            contents = [message for message in session.lc_messages if isinstance(message, ToolMessage)]
            assert [message.tool_call_id for message in contents] == (["prepare-1", "write-1"] if downstream_tool else ["prepare-1"])
            assert all("incomplete stream" not in item["content"] for item in session.record)
            assert model.attempts == model.fail_attempt + 1

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_native_mixed_approval_batch_preserves_successful_sibling(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            calls = []

            async def approve_a():
                calls.append("a")
                return pending_tool_resolution(tool_call_id="a", name="approve_a", metadata={"action_id": "a"})

            async def approve_b():
                calls.append("b")
                return pending_tool_resolution(tool_call_id="b", name="approve_b", metadata={"action_id": "b"})

            async def read():
                calls.append("read")
                return "durable sibling result"

            tools = [StructuredTool.from_function(coroutine=function, name=function.__name__, description="Fake tool")
                     for function in (approve_a, approve_b, read)]
            session = build_session(monkeypatch, tmp_path, tools=tools, responses=[
                AIMessage(content="", tool_calls=[
                    {"id": name, "name": function.__name__, "args": {}}
                    for name, function in (("a", approve_a), ("b", approve_b), ("read", read))
                ]), AIMessage(content="mixed batch complete"),
            ])
            await session.send_message("execute", max_rounds=4)
            await session.refresh_checkpoint_projection()
            assert set(session.pending_tool_resolutions) == {"a", "b"}
            messages = [message for message in session.lc_messages if isinstance(message, ToolMessage)]
            assert [(message.tool_call_id, message.content) for message in messages] == [("read", "durable sibling result")]
            assert sorted(calls) == ["a", "b", "read"]

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_native_approval_cannot_skip_unfinished_sibling(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            approvals, reads = [], []

            async def approve():
                approvals.append(True)
                return pending_tool_resolution(tool_call_id="approval", name="approve", metadata={"action_id": "action"})

            async def read():
                reads.append(True)
                if len(reads) == 1:
                    raise RuntimeError("synthetic sibling failed")
                return "sibling recovered"

            tools = [StructuredTool.from_function(coroutine=function, name=function.__name__, description="Fake tool")
                     for function in (approve, read)]
            session = build_session(monkeypatch, tmp_path, tools=tools, responses=[
                AIMessage(content="", tool_calls=[{"id": "approval", "name": "approve", "args": {}},
                                                 {"id": "read", "name": "read", "args": {}}]),
                AIMessage(content="finished"),
            ])
            with pytest.raises(RuntimeError, match="synthetic sibling failed"):
                await session.send_message("execute", max_rounds=4)
            await session.resume_checkpoint()
            assert set(session.pending_tool_resolutions) == {"approval"}
            assert approvals == [True] and reads == [True, True]

    asyncio.run(scenario())


@pytest.mark.parametrize("backend,cold", [("sqlite", False), ("sqlite", True)])
def test_cancelled_parallel_batch_after_writes_preserves_sibling_while_waiting(
    monkeypatch, tmp_path, backend, cold, caplog,
):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            calls = []
            written_tool_ids: set[str] = set()
            both_writes_persisted = asyncio.Event()
            before_step_finalize = asyncio.Event()
            original_put_writes = saver.aput_writes
            original_put = saver.aput

            async def observe_put_writes(config, writes, task_id, task_path=""):
                await original_put_writes(config, writes, task_id, task_path)
                for channel, value in writes:
                    if channel != "messages":
                        continue
                    items = value if isinstance(value, list) else [value]
                    for item in items:
                        if isinstance(item, ToolMessage):
                            written_tool_ids.add(item.tool_call_id)
                if {"call-a", "call-b"}.issubset(written_tool_ids):
                    both_writes_persisted.set()

            async def cancel_before_step_commit(config, checkpoint, metadata, new_versions):
                if metadata.get("source") == "loop" and metadata.get("step") == 2:
                    await asyncio.wait_for(both_writes_persisted.wait(), timeout=5)
                    before_step_finalize.set()
                    await asyncio.Event().wait()
                return await original_put(config, checkpoint, metadata, new_versions)

            monkeypatch.setattr(saver, "aput_writes", observe_put_writes)
            monkeypatch.setattr(saver, "aput", cancel_before_step_commit)

            async def propose():
                calls.append("propose")
                return pending_tool_resolution(
                    tool_call_id="call-a", name="propose", metadata={"action_id": "action-a"},
                )

            async def edit_workspace():
                calls.append("edit_workspace")
                return "ok: edited"

            tools = [
                StructuredTool.from_function(coroutine=propose, name="propose", description="Paid proposal"),
                StructuredTool.from_function(coroutine=edit_workspace, name="edit_workspace", description="Edit workspace"),
            ]
            model = ScriptedModel(responses=[
                AIMessage(content="", tool_calls=[
                    {"id": "call-a", "name": "propose", "args": {}},
                    {"id": "call-b", "name": "edit_workspace", "args": {}},
                ]),
                AIMessage(content="resumed cleanly"),
            ])
            session = build_session(monkeypatch, tmp_path)
            session.setup_graph(model, tools)

            running = asyncio.create_task(session.send_message("run both", max_rounds=4))
            await asyncio.wait_for(before_step_finalize.wait(), timeout=5)
            running.cancel()
            with pytest.raises(asyncio.CancelledError):
                await running

            # Verify exact checkpoint state: step 1 loop checkpoint has both
            # pending writes persisted, but no step 2 loop checkpoint yet.
            saved = await saver.aget_tuple(session._checkpoint_config())
            assert saved is not None
            assert saved.metadata.get("source") == "loop"
            assert saved.metadata.get("step") == 1
            committed_tool_ids = {
                m.tool_call_id
                for m in (saved.checkpoint.get("channel_values") or {}).get("messages") or []
                if isinstance(m, ToolMessage)
            }
            assert committed_tool_ids == set()
            pending_tool_ids = {
                item.tool_call_id
                for _, channel, value in (saved.pending_writes or [])
                if channel == "messages"
                for item in (value if isinstance(value, list) else [value])
                if isinstance(item, ToolMessage)
            }
            assert pending_tool_ids == {"call-a", "call-b"}

            # Restore normal saver methods before resuming.
            monkeypatch.setattr(saver, "aput", original_put)
            monkeypatch.setattr(saver, "aput_writes", original_put_writes)

            if cold:
                await session.async_save(force=True, strict=True)
                session = AgentSession.load(session.session_id)
                session._check_and_compress_messages = no_op
                session.setup_graph(model, tools)

            caplog.clear()
            await session.refresh_checkpoint_projection()

            assert set(session.pending_tool_resolutions) == {"call-a"}
            assert session.status == "awaiting_tool_resolution"
            assert sorted(calls) == ["edit_workspace", "propose"]
            assert "strict sanitize" not in caplog.text
            assert len(model.received_messages) == 1

            # Final session state and record must retain the sibling ToolMessage.
            final_tools = {
                m.tool_call_id: m for m in session.lc_messages if isinstance(m, ToolMessage)
            }
            assert set(final_tools) == {"call-b"}
            assert final_tools["call-b"].content == "ok: edited"
            record_tool_ids = [
                entry["tool_call_id"] for entry in session.record if entry.get("type") == "tool"
            ]
            assert record_tool_ids == ["call-b"]

    asyncio.run(scenario())
