"""Fake-only SIGKILL fixture using the configured production native saver."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, ToolMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import StructuredTool

from src.agent.checkpoint_storage import close_checkpointer
from src.agent.session import AgentSession
import src.agent.session as session_module


class BoundaryModel(BaseChatModel):
    mode: str
    boundary: str
    directory: str

    @property
    def _llm_type(self):
        return 'local-checkpoint-boundary-fixture'

    def bind_tools(self, *_args, **_kwargs):
        return self

    def _generate(self, *_args, **_kwargs):
        raise AssertionError('only fake async streaming is supported')

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        path = Path(self.directory)
        with (path / 'model-calls').open('a') as output:
            output.write('call\n')
        if self.boundary == 'model' and self.mode == 'crash':
            yield ChatGenerationChunk(message=AIMessageChunk(content='partial not checkpointed'))
            (path / 'ready').write_text('model half output')
            await asyncio.Event().wait()
        if self.boundary == 'tool' and not any(isinstance(msg, ToolMessage) for msg in messages):
            yield ChatGenerationChunk(message=AIMessageChunk(content='', tool_call_chunks=[{
                'name': 'effect', 'args': '{}', 'id': 'boundary-effect', 'index': 0,
            }]))
            yield ChatGenerationChunk(message=AIMessageChunk(content='', response_metadata={'finish_reason': 'tool_calls'}))
            return
        yield ChatGenerationChunk(message=AIMessageChunk(content='recovered final'))
        yield ChatGenerationChunk(message=AIMessageChunk(content='', response_metadata={'finish_reason': 'stop'}))


async def main(directory, session_id, boundary, mode):
    path = Path(directory)
    session_module.SESSIONS_DIR = path
    session_module._build_injection_content = lambda: ('', [])
    async def effect():
        with (path / 'tool-effects').open('a') as output:
            output.write('effect\n')
            output.flush()
        if mode == 'crash':
            (path / 'ready').write_text('tool effect before result')
            await asyncio.Event().wait()
        return 'durable result'
    tool = StructuredTool.from_function(coroutine=effect, name='effect', description='Local fake effect')
    session = AgentSession(session_id=session_id, session_type='sub', agent_type='test') if mode == 'crash' else AgentSession.load(session_id)
    assert session is not None
    before = (path / 'model-calls').read_text() if mode == 'resume' else ''
    async def no_compression():
        pass
    session._check_and_compress_messages = no_compression
    session.setup_graph(BoundaryModel(mode=mode, boundary=boundary, directory=directory), [tool] if boundary == 'tool' else [])
    events = []
    async def callback(event):
        events.append(event)
    try:
        if mode == 'crash':
            await session.send_message('run local fixture', callback, max_rounds=4)
        else:
            await session.refresh_checkpoint_projection()
            assert (path / 'model-calls').read_text() == before, 'cold loading must not execute a model'
            reply = await session.resume_checkpoint(callback)
            await session.async_save(force=True, strict=True)
            (path / 'outcome.json').write_text(json.dumps({
                'reply': reply,
                'ends': sum(e['type'] == 'stream_end' for e in events),
                'record': session.record,
                'tools': len((path / 'tool-effects').read_text().splitlines()) if boundary == 'tool' else 0,
            }))
    finally:
        await close_checkpointer()


if __name__ == '__main__':
    asyncio.run(main(*sys.argv[1:]))
