"""Fake preparation paused after its forced receipt save, before graph input."""
from __future__ import annotations

import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage

import src.agent.session as session_module
import src.config as config
from src.agent.session import AgentSession
from tests.test_session_checkpoint import native_saver
from tests.test_tool_input_recovery import ScriptedModel


async def main(backend, directory, session_id, later):
    path = Path(directory)
    config.SESSION_CHECKPOINT_ENABLED = True
    session_module.SESSIONS_DIR = path
    session_module._build_injection_content = lambda: ("", [])
    async with native_saver(backend, path) as saver:
        async def ready():
            return saver

        sys.modules["src.agent.checkpoint_storage"] = SimpleNamespace(require_checkpoint_available=ready)
        session = AgentSession(session_id=session_id, session_type="sub", agent_type="test")
        session.setup_graph(ScriptedModel(responses=[AIMessage(content="previous answer")]), [])

        async def no_compression():
            pass

        session._check_and_compress_messages = no_compression
        if later == "true":
            await session.send_message("previous input")

        async def preparation():
            (path / "preparing").touch()
            await asyncio.Event().wait()

        session._check_and_compress_messages = preparation
        await session.send_message("killed input")


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
