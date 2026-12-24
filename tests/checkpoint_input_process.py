"""Fake-only fixture frozen immediately after the native input commit."""
from __future__ import annotations

import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.tools import StructuredTool

import src.agent.session as session_module
import src.config as config
from src.agent.session import AgentSession
from tests.test_checkpoint_recursion_budget import tool_requests
from tests.test_session_checkpoint import native_saver
from tests.test_tool_input_recovery import ScriptedModel


class InputBoundaryModel(ScriptedModel):
    directory: str

    def _next(self, kwargs):
        (Path(self.directory) / "model-called").write_text("called")
        return super()._next(kwargs)


async def main(backend, directory, session_id, rounds, mismatch):
    path = Path(directory)
    config.SESSION_CHECKPOINT_ENABLED = True
    session_module.SESSIONS_DIR = path
    session_module._build_injection_content = lambda: ("", [])
    async with native_saver(backend, path) as saver:
        async def ready():
            return saver

        sys.modules["src.agent.checkpoint_storage"] = SimpleNamespace(require_checkpoint_available=ready)
        original_put = saver.aput
        frozen = asyncio.Event()
        input_committed = False

        async def input_boundary(cfg, checkpoint, metadata, versions):
            nonlocal input_committed
            if metadata["source"] == "input":
                if mismatch == "thread":
                    cfg = {**cfg, "configurable": {**cfg["configurable"], "thread_id": f"{session_id}:foreign-turn"}}
                await original_put(cfg, checkpoint, metadata, versions)
                input_committed = True
                (path / "input-committed").write_text("ready")
            elif not input_committed:
                return await original_put(cfg, checkpoint, metadata, versions)
            # Prevent later checkpoint commits while the parent sends SIGKILL.
            await frozen.wait()

        async def no_later_writes(*args, **kwargs):
            await frozen.wait()

        saver.aput = input_boundary
        saver.aput_writes = no_later_writes

        async def write():
            (path / "tool-called").write_text("called")
            return "saved"

        tool = StructuredTool.from_function(coroutine=write, name="write", description="Fake write")
        model = InputBoundaryModel(directory=directory, responses=tool_requests(30, prefix="input"))
        session = AgentSession(session_id=session_id, session_type="sub", agent_type="test")
        session.setup_graph(model, [tool])
        original_prepare = session._prepare_checkpoint_input

        async def prepare(initial_state):
            state = await original_prepare(initial_state)
            if mismatch == "session":
                state["session_id"] = "foreign-session"
            elif mismatch == "turn":
                state["metadata"] = {**state["metadata"], "checkpoint_turn_id": "foreign-turn"}
            return state

        session._prepare_checkpoint_input = prepare

        async def no_compression():
            pass

        session._check_and_compress_messages = no_compression
        await session.send_message("original input", max_rounds=int(rounds))


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
