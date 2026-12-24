"""Checkpoint usage is captured after provider request metadata is finalized."""
from __future__ import annotations

import asyncio
from copy import deepcopy

import httpx
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.agent.session import AgentSession
from src.core.model_call_metering import (
    observe_http_response, wrap_llm_with_model_call_metering,
)
from tests.model_timeout_harness import bind_meter
from tests.test_session_checkpoint import build_session, install_saver, native_saver


class HeaderModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "checkpoint-header-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise AssertionError("only async fake model calls are allowed")

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        observe_http_response(httpx.Response(
            200, headers={"X-Oneapi-Request-Id": "gateway-request-1"},
        ))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(
            content="finished", response_metadata={"id": "provider-completion-1"},
            usage_metadata={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
        ))])


class DelayedMeter:
    def __init__(self, output_consumed):
        self.output_consumed = output_consumed
        self.reports = []

    async def report(self, usage):
        # Keep the provider wrapper open until the Session stream has consumed
        # on_chat_model_end. Its request-id stamp/observer run after that event.
        await asyncio.wait_for(self.output_consumed.wait(), timeout=3)
        self.reports.append(usage)


@pytest.mark.parametrize("backend", ["sqlite"])
def test_native_usage_retains_provider_metadata_without_metering_replay(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session = build_session(monkeypatch, tmp_path)
            session.runtime_scope = "workflow"  # Inspect durable END before its recipient saves.
            session.model_id = "demo:header-model"
            consumed = asyncio.Event()
            append = session._append_to_record
            async def append_and_signal(message):
                entry = await append(message)
                if isinstance(message, AIMessage):
                    consumed.set()
                return entry
            session._append_to_record = append_and_signal
            meter = DelayedMeter(consumed)
            bind_meter(meter)
            model = wrap_llm_with_model_call_metering(HeaderModel())
            session.setup_graph(model, [])
            try:
                assert await session.send_message("request", checkpoint_recipient={"kind": "workflow"}) == "finished"
                assert len(meter.reports) == 1
                rows = session.get_token_usage_calls()
                assert len(rows) == session._llm_call_count == 1
                assert rows[0]["call_id"] == f"{session.session_id}:1"
                assert rows[0]["http_request_id"] == "gateway-request-1"
                assert rows[0]["http_request_id_header"] == "x-oneapi-request-id"
                assert rows[0]["provider_completion_id"] == "provider-completion-1"
                assert rows[0]["total_tokens"] == 7
                totals = deepcopy(session.get_cumulative_token_usage())
                assert totals["demo:header-model"]["call_count"] == 1
                assert totals["demo:header-model"]["total_tokens"] == 7
                snapshot = await session._checkpoint_snapshot()
                persisted = snapshot.values["session_usage"]["token_usage_calls"]
                assert persisted == rows

                # The JSON baseline deliberately predates this response. Native
                # read repair restores the same complete row without new meter
                # reports or cumulative usage increments.
                restored = AgentSession.load(session.session_id)
                await restored.refresh_checkpoint_projection()
                await restored.refresh_checkpoint_projection()
                assert restored.get_token_usage_calls() == rows
                assert restored.get_cumulative_token_usage() == totals
                assert restored._llm_call_count == 1
                assert len(meter.reports) == 1
            finally:
                bind_meter()
    asyncio.run(scenario())
