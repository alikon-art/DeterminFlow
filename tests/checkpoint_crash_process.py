"""Subprocess-only fake model fixture for the C11 SIGKILL acceptance case."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool

import src.config as config
import src.agent.session as session_module
from src.agent.session import AgentSession
from src.core.model_call_metering import wrap_llm_with_model_call_metering
from tests.model_timeout_harness import bind_meter


def note(path, phase):
    with (path / "meter-events.jsonl").open("a") as output:
        output.write(json.dumps({"phase": phase}) + "\n")


class CrashModel(BaseChatModel):
    mode: str
    fixture_path: str

    @property
    def _llm_type(self):
        return "checkpoint-crash-fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise AssertionError("only async fake model calls are allowed")

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        path = Path(self.fixture_path)
        note(path, "start")
        if not any(isinstance(message, ToolMessage) for message in messages):
            assert self.mode.startswith("crash"), "resume discarded the durable tool result"
            output = AIMessage(content="", tool_calls=[{"id": "effect-1", "name": "write_once", "args": {}}])
        else:
            assert any(isinstance(message, ToolMessage) and message.content == "durable receipt" for message in messages)
            if self.mode.startswith("crash"):
                # astream_events has started the next model, so sync durability
                # must have committed the successful ToolNode output already.
                (path / "next-model-started").write_text("ready")
                await asyncio.Event().wait()
            output = AIMessage(content="resumed from durable tool result")
        output.usage_metadata = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
        return ChatResult(generations=[ChatGeneration(message=output)])


class FakeMeter:
    def __init__(self, path):
        self.path = path

    async def report(self, usage):
        note(self.path, "report")


@asynccontextmanager
async def saver_for(backend, path):
    assert backend == "sqlite"
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    async with AsyncSqliteSaver.from_conn_string(str(path / "native.sqlite")) as saver:
        yield saver


async def main(backend, directory, session_id, mode):
    path = Path(directory)
    config.SESSION_CHECKPOINT_ENABLED = True
    session_module.SESSIONS_DIR = path
    bind_meter(FakeMeter(path))
    async with saver_for(backend, path) as saver:
        async def ready():
            return saver
        sys.modules["src.agent.checkpoint_storage"] = SimpleNamespace(
            require_checkpoint_available=ready, get_checkpointer=ready,
        )
        # Test-only measurements. Nothing is inserted into production nodes or
        # persisted graph channels; every measurement is a completed native put.
        for operation in ("aput", "aput_writes"):
            original = getattr(saver, operation)
            def measure(name, original_method):
                async def measured(*args, **kwargs):
                    started = time.monotonic()
                    result = await original_method(*args, **kwargs)
                    with (path / "saver-metrics.jsonl").open("a") as output:
                        output.write(json.dumps({"operation": name, "elapsed_seconds": time.monotonic() - started}) + "\n")
                    checkpoint = args[1] if name == "aput" and len(args) > 1 else {}
                    messages = checkpoint.get("channel_values", {}).get("messages", [])
                    if (mode == "crash-before-model" and messages
                            and isinstance(messages[-1], ToolMessage)):
                        # The native put is committed, but sync durability has
                        # not returned control to the next model superstep.
                        (path / "tool-checkpoint-committed").write_text("ready")
                        await asyncio.Event().wait()
                    return result
                return measured
            setattr(saver, operation, measure(operation, original))

        async def write_once():
            with (path / "tool-count").open("a") as output:
                output.write("effect\n")
                output.flush()
                os.fsync(output.fileno())
            return "durable receipt"
        tool = StructuredTool.from_function(coroutine=write_once, name="write_once", description="An audited fake effect")
        if mode.startswith("crash"):
            session = AgentSession(session_id=session_id, session_type="sub", agent_type="test")
        else:
            session = AgentSession.load(session_id)
            assert session is not None
            meter_before = (path / "meter-events.jsonl").read_text()
            # A read repairs stale record/context even before Graph setup.
            await session.refresh_checkpoint_projection()
            assert (path / "meter-events.jsonl").read_text() == meter_before
            assert session._llm_call_count == 1
            assert [item["call_id"] for item in session.get_token_usage_calls()] == [f"{session_id}:1"]
            assert sum(entry["type"] == "tool" for entry in session.record) == 1
        async def no_compression():
            return None
        session._check_and_compress_messages = no_compression
        model = wrap_llm_with_model_call_metering(CrashModel(mode=mode, fixture_path=directory))
        session.setup_graph(model, [tool])
        events = []
        async def callback(event):
            events.append(event)
        if mode.startswith("crash"):
            await session.send_message("write once and report", callback, max_rounds=4)
        else:
            reply = await session.resume_checkpoint(callback)
            await session.async_save(force=True, strict=True)
            storage_bytes = sum(item.stat().st_size for item in path.glob("native.sqlite*"))
            outcome = {
                "tools": len((path / "tool-count").read_text().splitlines()),
                "reply": reply, "stream_ends": sum(event["type"] == "stream_end" for event in events),
                "tool_records": sum(entry["type"] == "tool" for entry in session.record),
                "storage_bytes": storage_bytes,
                "native_deleted": await saver.aget_tuple(session._checkpoint_config()) is None,
                "result_saved_turn_id": session.session_checkpoint.get("result_saved_turn_id"),
                "turn_id": session.session_checkpoint["turn_id"],
                "storage_measurement": "sqlite files including wal/shm",
                "call_ids": [row["call_id"] for row in session.get_token_usage_calls()],
                "cumulative": session.get_cumulative_token_usage(),
            }
            (path / "outcome.json").write_text(json.dumps(outcome))


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
