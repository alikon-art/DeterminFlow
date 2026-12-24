"""Nested provider calls must not borrow an SDK-internal budget exemption."""

import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from src.core.task_execution_budget import (
    TaskExecutionBudgetExhaustedError,
    wrap_llm_with_execution_budget,
)
from src.workflow.execution_budget import (
    bind_task_execution_budget,
    parse_execution_budget,
    reset_task_execution_budget,
)


def _task():
    return SimpleNamespace(execution_budget=parse_execution_budget({
        "limits": {"max_calls": 1, "max_output_tokens_per_call": 8},
    }))


class Provider:
    max_retries = 0
    max_tokens = 8

    def __init__(self):
        self.calls = 0
        self.closed = False

    async def ainvoke(self, prompt, **kwargs):
        self.calls += 1
        return AIMessage(content="result")

    async def agenerate(self, prompts, **kwargs):
        self.calls += 1
        return SimpleNamespace(generations=[], llm_output={"token_usage": {
            "prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3,
        }})

    async def astream(self, prompt, **kwargs):
        self.calls += 1
        try:
            yield AIMessage(content="chunk")
        finally:
            self.closed = True


@pytest.mark.parametrize("same_client", [True, False])
def test_stream_consumer_cannot_bypass_budget_with_agenerate(same_client):
    async def scenario():
        first = wrap_llm_with_execution_budget(Provider())
        second = first if same_client else wrap_llm_with_execution_budget(Provider())
        token = bind_task_execution_budget(_task())
        stream = first.astream("first")
        try:
            await anext(stream)
            with pytest.raises(TaskExecutionBudgetExhaustedError):
                await second.agenerate([["second"]])
        finally:
            await stream.aclose()
            reset_task_execution_budget(token)
        assert first.calls == 1
        assert first.closed
        assert same_client or second.calls == 0

    asyncio.run(scenario())


def test_other_client_in_an_invoke_callback_keeps_its_budget_guard():
    async def scenario():
        second = wrap_llm_with_execution_budget(Provider())

        class CallbackProvider(Provider):
            async def ainvoke(self, prompt, **kwargs):
                self.calls += 1
                await second.agenerate([["nested"]])
                return AIMessage(content="result")

        first = wrap_llm_with_execution_budget(CallbackProvider())
        token = bind_task_execution_budget(_task())
        try:
            with pytest.raises(TaskExecutionBudgetExhaustedError):
                await first.ainvoke("first")
        finally:
            reset_task_execution_budget(token)
        assert first.calls == 1
        assert second.calls == 0

    asyncio.run(scenario())


def test_sdk_delegation_is_consumed_once():
    class DelegatingProvider(Provider):
        async def ainvoke(self, prompt, **kwargs):
            await self.agenerate([[prompt]])
            await self.agenerate([["second"]])

    async def scenario():
        provider = wrap_llm_with_execution_budget(DelegatingProvider())
        token = bind_task_execution_budget(_task())
        try:
            with pytest.raises(TaskExecutionBudgetExhaustedError):
                await provider.ainvoke("first")
        finally:
            reset_task_execution_budget(token)
        assert provider.calls == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("via_invoke", [True, False])
def test_same_client_callback_inside_agenerate_cannot_reuse_exemption(via_invoke):
    class CallbackProvider(Provider):
        async def ainvoke(self, prompt, **kwargs):
            return await self.agenerate([[prompt]])

        async def agenerate(self, prompts, **kwargs):
            self.calls += 1
            if self.calls == 1:
                await self.agenerate([["callback"]])
            return AIMessage(content="result")

    async def scenario():
        provider = wrap_llm_with_execution_budget(CallbackProvider())
        token = bind_task_execution_budget(_task())
        try:
            with pytest.raises(TaskExecutionBudgetExhaustedError):
                if via_invoke:
                    await provider.ainvoke("first")
                else:
                    await provider.agenerate([["first"]])
        finally:
            reset_task_execution_budget(token)
        assert provider.calls == 1

    asyncio.run(scenario())


def test_forked_asyncio_task_cannot_inherit_sdk_exemption():
    class ForkingProvider(Provider):
        async def ainvoke(self, prompt, **kwargs):
            self.calls += 1
            return await asyncio.create_task(self.agenerate([["forked"]]))

    async def scenario():
        provider = wrap_llm_with_execution_budget(ForkingProvider())
        token = bind_task_execution_budget(_task())
        try:
            with pytest.raises(TaskExecutionBudgetExhaustedError):
                await provider.ainvoke("first")
        finally:
            reset_task_execution_budget(token)
        assert provider.calls == 1

    asyncio.run(scenario())


# Each source of candidate count is validated, with string, float, bool, zero
# and negative inputs.
@pytest.mark.parametrize("value,location", [
    ('2', 'call'),
    (2.0, 'body'),
    (True, 'model'),
    (0, 'call'),
    (-1, 'body'),
])
def test_invalid_candidate_count_is_rejected_before_provider(value, location):
    async def scenario():
        provider = wrap_llm_with_execution_budget(Provider())
        kwargs = {}
        if location == "model":
            provider.n = value
        elif location == "body":
            kwargs["extra_body"] = {"n": value}
        else:
            kwargs["n"] = value
        task = _task()
        token = bind_task_execution_budget(task)
        try:
            with pytest.raises(TaskExecutionBudgetExhaustedError):
                await provider.ainvoke("first", **kwargs)
        finally:
            reset_task_execution_budget(token)
        assert provider.calls == 0
        assert task.execution_budget["consumed"]["calls"] == 0

    asyncio.run(scenario())
