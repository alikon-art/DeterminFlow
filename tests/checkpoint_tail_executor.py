"""Test-only boot of the real Executor, holding one original final save."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.agent.session_final_save as final_save

original = final_save.final_runtime_save
gate_used = False


async def hold_original(session, **kwargs):
    global gate_used
    directory = Path(os.environ["DETERMINFLOW_TEST_TAIL_HOLD_DIR"])
    if not gate_used and session.runtime_scope == "workflow" and session.node_id == "writer":
        gate_used = True
        (directory / "ready.json").write_text(json.dumps({"session_id": session.session_id, "pid": os.getpid()}))
        async with asyncio.timeout(60):
            while not (directory / "release").exists():
                await asyncio.sleep(.01)
        result = await original(session, **kwargs)
        (directory / "saved.json").write_text(json.dumps({"session_id": session.session_id, "pid": os.getpid()}))
        return result
    return await original(session, **kwargs)


final_save.final_runtime_save = hold_original
runpy.run_module("src.workflow.executor_worker", run_name="__main__")
