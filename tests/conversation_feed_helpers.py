"""Fake streaming models and a direct session driver for conversation tests."""

from __future__ import annotations

from contextlib import asynccontextmanager
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, AsyncIterator

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from openai import InternalServerError
from pydantic import Field

import src.agent.session as session_module
import src.agent.session_lifecycle as lifecycle_module
import src.config as config
from src.agent.checkpoint_storage import CheckpointUnavailableError
from src.agent.invocation_events import forward_stream_end
from src.agent.session import AgentSession
from src.core.conversation_feed import ConversationSequencer, build_conversation_snapshot


class ScriptedAsyncModel(BaseChatModel):
    """Fake streaming chat model supporting multi-chunk streams, delays, errors, and tool calls.

    Each step in ``steps`` is one of:
    - ``AIMessage``: emitted in one chunk (or split by ``chunks`` if wrapped in a dict).
    - ``dict`` with keys:
      - ``chunks``: list[str] text chunks to stream
      - ``tool_calls``: optional list[dict] tool calls (each with id, name, args)
      - ``on_chunk``: optional async callable ``(chunk_index, text) -> None``
      - ``error``: optional Exception to raise (before chunks or after ``error_after_chunks``)
      - ``error_after_chunks``: int (default 0)
      - ``reasoning_chunks``: optional list[str] reasoning chunks
    - ``Exception``: raised immediately when the model step starts.
    """

    steps: list[Any] = Field(default_factory=list)
    position: int = 0
    received_messages: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-conversation-feed-test"

    def bind_tools(self, tools, **kwargs):
        return self

    def _next_step(self) -> Any:
        step = self.steps[self.position]
        self.position += 1
        return step

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.received_messages.append(list(messages))
        step = self._next_step()
        if isinstance(step, Exception):
            raise step
        if isinstance(step, AIMessage):
            return ChatResult(generations=[ChatGeneration(message=step)])
        if isinstance(step, dict):
            if step.get("error"):
                raise step["error"]
            text = "".join(step.get("chunks", ()))
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content=text,
                            tool_calls=list(step.get("tool_calls") or []),
                        )
                    )
                ]
            )
        raise TypeError(f"Unsupported step: {step!r}")

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        self.received_messages.append(list(messages))
        step = self._next_step()
        if isinstance(step, Exception):
            raise step
        if isinstance(step, AIMessage):
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=step.content,
                    tool_call_chunks=[
                        {
                            "id": call["id"],
                            "name": call["name"],
                            "index": index,
                            "args": json.dumps(call["args"], ensure_ascii=False),
                        }
                        for index, call in enumerate(step.tool_calls)
                    ],
                )
            )
            return
        if isinstance(step, dict):
            error = step.get("error")
            error_after = int(step.get("error_after_chunks", 0))
            if error is not None and error_after <= 0:
                raise error
            for idx, text in enumerate(step.get("chunks", ())):
                yield ChatGenerationChunk(message=AIMessageChunk(content=text))
                if error is not None and idx + 1 == error_after:
                    raise error
            for index, call in enumerate(step.get("tool_calls") or ()):
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content="",
                        tool_call_chunks=[
                            {
                                "id": call["id"],
                                "name": call["name"],
                                "index": index,
                                "args": json.dumps(call["args"], ensure_ascii=False),
                            }
                        ],
                    )
                )
            return
        raise TypeError(f"Unsupported step: {step!r}")

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs) -> AsyncIterator[ChatGenerationChunk]:
        self.received_messages.append(list(messages))
        step = self._next_step()
        if isinstance(step, Exception):
            raise step
        if isinstance(step, AIMessage):
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=step.content,
                    tool_call_chunks=[
                        {
                            "id": call["id"],
                            "name": call["name"],
                            "index": index,
                            "args": json.dumps(call["args"], ensure_ascii=False),
                        }
                        for index, call in enumerate(step.tool_calls)
                    ],
                )
            )
            return
        if isinstance(step, dict):
            error = step.get("error")
            error_after = int(step.get("error_after_chunks", 0))
            on_chunk = step.get("on_chunk")
            for text in step.get("reasoning_chunks", ()):
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content="",
                        additional_kwargs={"reasoning_content": text},
                    )
                )
            if error is not None and error_after <= 0:
                raise error
            for idx, text in enumerate(step.get("chunks", ())):
                if on_chunk is not None:
                    await on_chunk(idx, text)
                yield ChatGenerationChunk(message=AIMessageChunk(content=text))
                if error is not None and idx + 1 == error_after:
                    raise error
            for index, call in enumerate(step.get("tool_calls") or ()):
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content="",
                        tool_call_chunks=[
                            {
                                "id": call["id"],
                                "name": call["name"],
                                "index": index,
                                "args": json.dumps(call["args"], ensure_ascii=False),
                            }
                        ],
                    )
                )
            return
        raise TypeError(f"Unsupported step: {step!r}")


@asynccontextmanager
async def sqlite_checkpoint_saver(tmp_path: Path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "checkpoints.sqlite"
    async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
        yield saver


def install_sqlite_checkpoint(monkeypatch, saver) -> None:
    async def ready():
        return saver

    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", True, raising=False)
    monkeypatch.setitem(
        sys.modules,
        "src.agent.checkpoint_storage",
        SimpleNamespace(
            get_checkpointer=ready,
            require_checkpoint_available=ready,
            CheckpointUnavailableError=CheckpointUnavailableError,
        ),
    )


def isolate_sessions_dir(monkeypatch, tmp_path: Path) -> None:
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "SESSIONS_DIR", sessions_dir, raising=False)
    monkeypatch.setattr(session_module, "SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(session_module, "_build_injection_content", lambda *a, **kw: ("", []))


class SessionDriver:
    """Run turns on one session and collect the events a chat client receives."""

    def __init__(self, session: AgentSession) -> None:
        self.session = session
        self.events: list[dict[str, Any]] = []

    async def emit_chat(self, event: dict[str, Any]) -> None:
        self.events.append(deepcopy(event))

    async def emit_event(self, event: dict[str, Any]) -> None:
        return None

    async def _callback(self, event: dict[str, Any]) -> None:
        if event.get("type") == "stream_end":
            await forward_stream_end(self, self.session.session_id, self.session, event)
        else:
            await self.emit_chat(event)

    async def invoke(self, message: str, **kwargs: Any) -> str:
        return await self.session.send_message(message, self._callback, **kwargs)

    async def resume_checkpoint(self, **kwargs: Any) -> str:
        return await self.session.resume_checkpoint(event_callback=self._callback, **kwargs)

    def snapshot(self) -> dict[str, Any]:
        return build_conversation_snapshot(self.session, sequencer=ConversationSequencer())


def service_unavailable_error() -> InternalServerError:
    """A provider 503 that the model step retry classifies as service_unavailable."""
    request = httpx.Request("POST", "https://example.com/v1/chat/completions")
    body = {"error": {"message": "upstream failure", "code": "service_unavailable"}}
    response = httpx.Response(503, request=request, json=body)
    return InternalServerError(f"Error code: 503 - {body}", response=response, body=body)
