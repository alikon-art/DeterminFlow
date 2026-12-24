from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI

from src.compression.strategies.full import FullCompactStrategy
from src.core.llm_client import _wrap_llm_with_retry
from src.core.provider_errors import is_permanent_provider_error
from src.core.task_execution_budget import (
    TASK_EXECUTION_BUDGET_SCHEMA,
    TaskExecutionBudgetExhaustedError,
    TaskExecutionBudgetPersistenceError,
    wrap_llm_with_execution_budget,
)
from src.workflow.definition import WorkflowNode, WorkflowTask
from src.workflow.execution_budget import (
    bind_task_execution_budget,
    parse_execution_budget,
    reset_task_execution_budget,
)
from src.workflow.failure_policy import can_auto_retry
from src.workflow.runtime_models import NodeExecutionState


def _limits(**kwargs) -> dict:
    return {
        "schema": TASK_EXECUTION_BUDGET_SCHEMA,
        "limits": kwargs,
    }


def _usage_message(prompt: int, completion: int, content: str = "ok") -> AIMessage:
    return AIMessage(
        content=content,
        response_metadata={
            "token_usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            }
        },
    )


class FakeProvider:
    def __init__(
        self,
        responses: list[AIMessage] | None = None,
        errors: list[Exception] | None = None,
        max_tokens: int | None = 32768,
    ):
        self.responses = list(responses or [])
        self.errors = list(errors or [])
        self.max_tokens = max_tokens
        self.calls: list[dict] = []

    async def _respond(self, llm_input, kwargs):
        self.calls.append({
            "input": llm_input,
            "max_tokens": self.max_tokens,
            "kwargs": kwargs,
        })
        if self.errors:
            raise self.errors.pop(0)
        if self.responses:
            return self.responses.pop(0)
        return _usage_message(1, 1)

    async def ainvoke(self, llm_input, *args, **kwargs):
        return await self._respond(llm_input, kwargs)

    # Like a real SDK, streaming does not route through the (wrapped) ainvoke.
    async def astream(self, llm_input, *args, **kwargs):
        yield await self._respond(llm_input, kwargs)


def _openai_json(usage: dict, *, n: int = 1) -> dict:
    choices = [
        {
            "index": index,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }
        for index in range(n)
    ]
    return {
        "id": "call-test",
        "object": "chat.completion",
        "created": 1,
        "model": "test",
        "choices": choices,
        "usage": usage,
    }


class RecordingTransport(httpx.MockTransport):
    def __init__(self, handler):
        self.payloads: list[dict] = []
        self.requests = 0

        def wrapped(request: httpx.Request) -> httpx.Response:
            self.requests += 1
            try:
                self.payloads.append(json.loads(request.content))
            except Exception:
                self.payloads.append(
                    {"_raw": request.content.decode("utf-8", "replace")}
                )
            return handler(request)

        super().__init__(wrapped)


def test_reserve_persist_failure_rolls_back_controller_and_task_snapshot():
    persist_calls = {"n": 0}

    async def persist():
        persist_calls["n"] += 1
        if persist_calls["n"] == 1:
            raise OSError("disk full")

    task = WorkflowTask(
        task_id="p07",
        execution_budget=parse_execution_budget(
            _limits(max_calls=2, max_output_tokens_per_call=8)
        ),
    )
    llm = FakeProvider(responses=[_usage_message(1, 1)])

    async def scenario():
        token = bind_task_execution_budget(task, persist=persist)
        try:
            wrap_llm_with_execution_budget(llm)
            with pytest.raises(OSError, match="disk full"):
                await llm.ainvoke("hello")
        finally:
            reset_task_execution_budget(token)

    asyncio.run(scenario())
    assert llm.calls == []
    assert task.execution_budget["consumed"] == {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    restored = WorkflowTask.from_dict(json.loads(json.dumps(task.to_dict())))
    assert restored.execution_budget["consumed"]["calls"] == 0


def test_reconcile_persist_failure_is_non_retryable_and_does_not_call_provider_twice(
    monkeypatch,
):
    persist_calls = {"n": 0}

    async def persist():
        persist_calls["n"] += 1
        if persist_calls["n"] == 2:
            raise OSError("disk full on reconcile")

    sleeps: list[float] = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr("src.core.llm_client.asyncio.sleep", fake_sleep)
    task = WorkflowTask(
        task_id="p08",
        execution_budget=parse_execution_budget(
            _limits(
                max_calls=5,
                max_output_tokens_per_call=8,
                max_total_tokens=10000,
            )
        ),
    )
    llm = FakeProvider(responses=[_usage_message(2, 1), _usage_message(2, 1)])

    async def scenario():
        token = bind_task_execution_budget(task, persist=persist)
        try:
            wrap_llm_with_execution_budget(llm)
            _wrap_llm_with_retry(llm, {"max_retries": 1, "delays": [0]})
            with pytest.raises(TaskExecutionBudgetPersistenceError):
                await llm.ainvoke("hello")
        finally:
            reset_task_execution_budget(token)

    asyncio.run(scenario())
    assert len(llm.calls) == 1
    assert sleeps == []
    assert task.execution_budget["consumed"]["calls"] == 1
    assert task.execution_budget["consumed"]["prompt_tokens"] == 2
    assert task.execution_budget["consumed"]["completion_tokens"] == 1
    error = TaskExecutionBudgetPersistenceError("预算核对结果无法写入任务快照")
    assert is_permanent_provider_error(error) is True
    node = WorkflowNode(id="writer", auto_retry_count=2)
    state = NodeExecutionState(status="failed", error=str(error))
    assert can_auto_retry(node, state) is False


def test_full_compact_does_not_retry_budget_exhaustion(monkeypatch):
    created = {"n": 0, "providers": []}
    sleeps: list[float] = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    def fake_create_llm(**_kwargs):
        created["n"] += 1
        provider = FakeProvider(
            responses=[AIMessage(content="<summary>compressed</summary>")]
        )
        wrap_llm_with_execution_budget(provider)
        created["providers"].append(provider)
        return provider

    monkeypatch.setattr("src.core.llm_client.create_llm", fake_create_llm)
    monkeypatch.setattr("src.compression.strategies.full.asyncio.sleep", fake_sleep)
    task = WorkflowTask(
        task_id="p19-exhaust",
        execution_budget=parse_execution_budget(
            _limits(max_calls=1, max_output_tokens_per_call=16)
        ),
    )
    strategy = FullCompactStrategy()
    monkeypatch.setattr(
        strategy,
        "_prepare_compressor_request",
        lambda *args, **kwargs: [HumanMessage(content="chapter")],
    )

    async def scenario():
        token = bind_task_execution_budget(task)
        try:
            first = await strategy._generate_summary(
                [HumanMessage(content="chapter")],
                max_retry_count=2,
            )
            with pytest.raises(TaskExecutionBudgetExhaustedError):
                await strategy._generate_summary(
                    [HumanMessage(content="chapter")],
                    max_retry_count=2,
                )
            return first
        finally:
            reset_task_execution_budget(token)

    first = asyncio.run(scenario())
    assert first == "compressed"
    assert created["n"] == 2
    assert sleeps == []
    assert sum(len(provider.calls) for provider in created["providers"]) == 1


def test_full_compact_does_not_retry_budget_persistence_error(monkeypatch):
    persist_calls = {"n": 0}
    created = {"n": 0}
    sleeps: list[float] = []

    async def persist():
        persist_calls["n"] += 1
        if persist_calls["n"] == 2:
            raise OSError("disk full on reconcile")

    async def fake_sleep(delay):
        sleeps.append(delay)

    def fake_create_llm(**_kwargs):
        created["n"] += 1
        provider = FakeProvider(
            responses=[AIMessage(content="<summary>compressed</summary>")]
        )
        wrap_llm_with_execution_budget(provider)
        return provider

    monkeypatch.setattr("src.core.llm_client.create_llm", fake_create_llm)
    monkeypatch.setattr("src.compression.strategies.full.asyncio.sleep", fake_sleep)
    task = WorkflowTask(
        task_id="p19-persist",
        execution_budget=parse_execution_budget(
            _limits(max_calls=3, max_output_tokens_per_call=16)
        ),
    )
    strategy = FullCompactStrategy()
    monkeypatch.setattr(
        strategy,
        "_prepare_compressor_request",
        lambda *args, **kwargs: [HumanMessage(content="chapter")],
    )

    async def scenario():
        token = bind_task_execution_budget(task, persist=persist)
        try:
            with pytest.raises(TaskExecutionBudgetPersistenceError):
                await strategy._generate_summary(
                    [HumanMessage(content="chapter")],
                    max_retry_count=2,
                )
        finally:
            reset_task_execution_budget(token)

    asyncio.run(scenario())
    assert created["n"] == 1
    assert sleeps == []
    assert task.execution_budget["consumed"]["calls"] == 1


def test_budget_context_rejects_n_greater_than_one_before_provider_call():
    async def handler(request):
        return httpx.Response(
            200,
            json=_openai_json(
                {"prompt_tokens": 2, "completion_tokens": 10, "total_tokens": 12},
                n=2,
            ),
        )

    rec = RecordingTransport(handler)
    task = WorkflowTask(
        task_id="p17",
        execution_budget=parse_execution_budget(
            _limits(
                max_output_tokens_per_call=4,
                max_completion_tokens=4,
                max_calls=2,
            )
        ),
    )

    async def scenario():
        async with httpx.AsyncClient(transport=rec) as http:
            llm = ChatOpenAI(
                model="test",
                api_key="test",
                base_url="https://unit.invalid/v1",
                max_retries=0,
                http_async_client=http,
                n=2,
            )
            token = bind_task_execution_budget(task)
            try:
                wrap_llm_with_execution_budget(llm)
                with pytest.raises(
                    TaskExecutionBudgetExhaustedError,
                    match="n=2",
                ):
                    await llm.ainvoke([HumanMessage(content="hello")])
            finally:
                reset_task_execution_budget(token)

    asyncio.run(scenario())
    assert rec.requests == 0
    assert task.execution_budget["consumed"]["calls"] == 0


def test_agenerate_is_metered_and_ainvoke_does_not_double_reserve():
    async def handler(request):
        return httpx.Response(
            200,
            json=_openai_json(
                {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
            ),
        )

    rec = RecordingTransport(handler)
    generate_task = SimpleNamespace(
        execution_budget=parse_execution_budget(
            _limits(max_calls=2, max_output_tokens_per_call=8)
        )
    )
    invoke_task = SimpleNamespace(
        execution_budget=parse_execution_budget(
            _limits(max_calls=2, max_output_tokens_per_call=8)
        )
    )

    async def scenario():
        async with httpx.AsyncClient(transport=rec) as http:
            llm = ChatOpenAI(
                model="test",
                api_key="test",
                base_url="https://unit.invalid/v1",
                max_retries=0,
                http_async_client=http,
            )
            wrap_llm_with_execution_budget(llm)
            generate_token = bind_task_execution_budget(generate_task)
            try:
                await llm.agenerate([[HumanMessage(content="hello")]])
            finally:
                reset_task_execution_budget(generate_token)
            after_generate = rec.requests
            invoke_token = bind_task_execution_budget(invoke_task)
            try:
                await llm.ainvoke([HumanMessage(content="hello-invoke")])
            finally:
                reset_task_execution_budget(invoke_token)
            return after_generate

    after_generate = asyncio.run(scenario())
    assert after_generate == 1
    assert rec.requests == 2
    assert generate_task.execution_budget["consumed"]["calls"] == 1
    assert invoke_task.execution_budget["consumed"]["calls"] == 1
    assert generate_task.execution_budget["consumed"]["prompt_tokens"] == 3
    assert invoke_task.execution_budget["consumed"]["prompt_tokens"] == 3
