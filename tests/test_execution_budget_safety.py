"""Persisted budget corruption must not grant another spending allowance."""
import copy
import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import HumanMessage

from src.core.llm_client import create_llm
from src.core.model_manager import ModelManager
from src.core.task_execution_budget import UsageObservation, estimate_provider_input
from src.workflow.execution_budget import (
    WorkflowTaskExecutionBudget, bind_task_execution_budget,
    reset_task_execution_budget, load_execution_budget_snapshot, parse_execution_budget,
)


@pytest.mark.parametrize('mutation', ['negative_counter', 'missing_counter', 'wrong_schema', 'invalid_limit'])
def test_corrupt_persisted_budget_cannot_be_reset_or_disabled(mutation):
    state = parse_execution_budget({'limits': {'max_calls': 2, 'max_total_tokens': 100}})
    state['consumed'] = {'calls': 2, 'prompt_tokens': 40, 'completion_tokens': 60, 'total_tokens': 100}
    state = copy.deepcopy(state)
    if mutation == 'negative_counter':
        state['consumed']['calls'] = -1
    elif mutation == 'missing_counter':
        del state['consumed']
    elif mutation == 'wrong_schema':
        state['schema'] = 'unrecognized'
    else:
        state['limits']['max_calls'] = 'unbounded'
    with pytest.raises(Exception):
        load_execution_budget_snapshot(state)


def test_absent_legacy_budget_remains_compatible():
    assert load_execution_budget_snapshot(None) is None


@pytest.mark.parametrize('usage', [
    UsageObservation(prompt_tokens=2, total_tokens=2),
    UsageObservation(prompt_tokens=2, completion_tokens=3, total_tokens=1),
    UsageObservation(prompt_tokens=0, completion_tokens=0, total_tokens=0),
])
def test_partial_or_inconsistent_usage_cannot_release_unknown_spend(usage):
    async def scenario():
        controller = WorkflowTaskExecutionBudget(parse_execution_budget({
            'limits': {'max_calls': 2, 'max_output_tokens_per_call': 10, 'max_total_tokens': 100},
        }))
        reservation = await controller.reserve_provider_call('hello')
        await controller.reconcile_provider_call(reservation, usage, failed=False, potentially_spent=True)
        consumed = controller.snapshot['consumed']
        assert consumed['total_tokens'] >= consumed['prompt_tokens'] + consumed['completion_tokens']
        if usage.completion_tokens is None:
            assert consumed['completion_tokens'] == 10
        if usage.prompt_tokens == 0:
            assert consumed['total_tokens'] == estimate_provider_input('hello').tokens + 10
        # A persistence exception/repeated callback must not refund a second time.
        before = controller.snapshot
        await controller.reconcile_provider_call(reservation, usage, failed=False, potentially_spent=True)
        assert controller.snapshot == before
    asyncio.run(scenario())


def test_sdk_payload_is_capped_without_mutating_shared_client(tmp_path, monkeypatch):
    config = tmp_path / 'models.json'
    config.write_text(json.dumps({
        'default_params': {}, 'retry': {'max_retries': 0, 'delays': []},
        'providers': {'local': {
            'provider_type': 'openai_compatible', 'api_format': 'openai',
            'name': 'Local test', 'base_url': 'https://unit.invalid/v1',
            'api_key': 'test-only', 'models': ['mock-model'],
            'hyperparameter_values': {'max_completion_tokens': 1000},
        }},
    }))
    manager = ModelManager(str(config))
    monkeypatch.setattr('src.core.model_manager.get_model_manager', lambda: manager)
    payloads = []

    async def handler(request):
        payloads.append(json.loads(request.content))
        await asyncio.sleep(0)
        return httpx.Response(200, json={
            'id': 'call-test', 'object': 'chat.completion', 'created': 1,
            'model': 'mock-model', 'choices': [{'index': 0, 'message': {
                'role': 'assistant', 'content': 'ok',
            }, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 2, 'total_tokens': 12},
        })

    def task(cap):
        return SimpleNamespace(execution_budget=parse_execution_budget({
            'limits': {'max_calls': 2, 'max_output_tokens_per_call': cap, 'max_total_tokens': 1000},
        }))

    async def scenario():
        first, second = task(8), task(3)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            token = bind_task_execution_budget(first)
            try:
                llm = create_llm(model_override='local:mock-model', streaming=False, http_async_client=http)
            finally:
                reset_task_execution_budget(token)
            assert llm.root_async_client.max_retries == 0
            original_cap = llm.max_tokens

            async def invoke(owner):
                token = bind_task_execution_budget(owner)
                try:
                    return await llm.ainvoke([HumanMessage(content='hello')], max_tokens=9999,
                                            max_completion_tokens=9999, extra_body={'max_tokens': 9999})
                finally:
                    reset_task_execution_budget(token)
            await asyncio.gather(invoke(first), invoke(second))
            assert sorted(p['max_completion_tokens'] for p in payloads) == [3, 8]
            assert all('max_tokens' not in p for p in payloads)
            assert llm.max_tokens == original_cap
            before = copy.deepcopy(first.execution_budget)
            await llm.ainvoke('independent call')
            assert first.execution_budget == before
            assert second.execution_budget['consumed']['calls'] == 1
    asyncio.run(scenario())


def test_real_sdk_stream_usage_and_hidden_retry_rejection():
    from langchain_openai import ChatOpenAI
    from src.core.task_execution_budget import (
        TaskExecutionBudgetExhaustedError, wrap_llm_with_execution_budget,
    )

    payloads = []

    async def handler(request):
        payloads.append(json.loads(request.content))
        chunks = [
            {'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': 'ok'}}]},
            {'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]},
            {'choices': [], 'usage': {'prompt_tokens': 7, 'completion_tokens': 2, 'total_tokens': 9}},
        ]
        body = ''.join('data: ' + json.dumps({
            'id': 'stream-test', 'object': 'chat.completion.chunk', 'created': 1,
            'model': 'test', **chunk,
        }) + '\n\n' for chunk in chunks) + 'data: [DONE]\n\n'
        return httpx.Response(200, headers={'content-type': 'text/event-stream'}, content=body)

    async def scenario():
        owner = SimpleNamespace(execution_budget=parse_execution_budget({'limits': {
            'max_calls': 2, 'max_output_tokens_per_call': 8, 'max_total_tokens': 1000,
        }}))
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            token = bind_task_execution_budget(owner)
            try:
                llm = ChatOpenAI(model='test', api_key='test', base_url='https://unit.invalid/v1',
                                 max_retries=0, http_async_client=http, stream_usage=True)
                wrap_llm_with_execution_budget(llm)
                chunks = [chunk async for chunk in llm.astream('hello')]
                assert ''.join(chunk.content for chunk in chunks) == 'ok'
                assert payloads[0]['max_completion_tokens'] == 8
                assert owner.execution_budget['consumed'] == {
                    'calls': 1, 'prompt_tokens': 7, 'completion_tokens': 2, 'total_tokens': 9,
                }
                unsafe = ChatOpenAI(model='test', api_key='test', base_url='https://unit.invalid/v1',
                                    max_retries=2, http_async_client=http)
                wrap_llm_with_execution_budget(unsafe)
                with pytest.raises(TaskExecutionBudgetExhaustedError, match='内部重试'):
                    await unsafe.ainvoke('hello')
                assert len(payloads) == 1
            finally:
                reset_task_execution_budget(token)
    asyncio.run(scenario())
