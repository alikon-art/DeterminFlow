"""Unified token count, coefficient resolution, sample wiring and backfill (no database)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import src.core.model_manager as model_manager_module
import src.token_calibration.coefficients as coefficients_module
from src.core.task_execution_budget import wrap_llm_with_execution_budget
from src.core.token_count import (
    IMAGE_BLOCK_TOKENS,
    MESSAGE_OVERHEAD_TOKENS,
    P95,
    REQUEST_OVERHEAD_TOKENS,
    count_message,
    count_request,
    count_text,
    estimate_request,
)
from src.session.context import set_session_context
from src.token_calibration import backfill
from src.token_calibration.coefficients import (
    CoefficientCache,
    coefficient_cache,
    reset_default_model_cache,
    resolve_coefficient,
)
from src.token_calibration.collector import shutdown_collector
from src.token_calibration.settings import CalibrationSettings
from src.token_calibration.store import (
    SOURCE_SAMPLES,
    STATUS_ACTIVE,
    CoefficientRow,
    bind_store,
)
from src.workflow.definition import WorkflowTask
from src.workflow.execution_budget import (
    bind_task_execution_budget,
    parse_execution_budget,
    reset_task_execution_budget,
)

LONG = "第一章 风起青萍之末。" * 400  # well above the 2000-token sample floor


class MemoryStore:
    """Stand-in for CalibrationStore; storage behavior is covered with real databases."""

    def __init__(self, rows=(), fail=False):
        self.samples = []
        self.rows = list(rows)
        self.fail = fail

    def insert_sample(self, sample):
        if self.fail:
            raise RuntimeError("database down")
        self.samples.append(sample)
        return True

    def list_coefficients(self):
        return list(self.rows)


class FakeManager:
    def __init__(self, providers, default="p:m"):
        self.providers = providers
        self.default = default

    def get_all_providers(self):
        return self.providers

    def get_default_model(self):
        return self.default

    def get_model_provider_type(self, provider_id, model_name):
        provider = self.providers[provider_id]
        return provider.get("models_config", {}).get(model_name, {}).get(
            "provider_type", provider.get("provider_type", "openai_compatible")
        )


@pytest.fixture
def calibration(monkeypatch):
    def install(store=None, providers=None):
        monkeypatch.setattr(
            model_manager_module, "_model_manager",
            FakeManager(providers or {"p": {"provider_type": "openai_compatible"}}),
        )
        bind_store(store)
        coefficient_cache().clear()
        reset_default_model_cache()
        return store

    yield install
    shutdown_collector(wait=True)
    bind_store(None)
    coefficient_cache().clear()
    reset_default_model_cache()


def _usage(prompt: int) -> AIMessage:
    return AIMessage(content="ok", response_metadata={"token_usage": {
        "prompt_tokens": prompt, "completion_tokens": 5, "total_tokens": prompt + 5,
    }})


class Provider:
    def __init__(self, response=None, error=None, model="p:m"):
        self.response = response
        self.error = error
        self.resolved_model_id = model
        self.max_tokens = 1000

    async def ainvoke(self, llm_input, *args, **kwargs):
        if self.error:
            raise self.error
        return self.response

    async def astream(self, llm_input, *args, **kwargs):
        yield await self.ainvoke(llm_input, *args, **kwargs)


# -- counting -------------------------------------------------------------


def test_request_count_covers_what_is_sent_and_skips_image_bytes():
    text_only = [SystemMessage("rules"), HumanMessage("question")]
    with_image = [SystemMessage("rules"), HumanMessage(content=[
        {"type": "text", "text": "question"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 200_000}},
    ])]
    assert count_request(with_image) == count_request(text_only) + IMAGE_BLOCK_TOKENS

    call = AIMessage("", tool_calls=[{"id": "c1", "name": "lookup", "args": {"q": LONG}}])
    assert count_message(call) >= MESSAGE_OVERHEAD_TOKENS + count_text(json.dumps({"q": LONG}, ensure_ascii=False))

    tools = [{"type": "function", "function": {"name": "lookup", "description": LONG}}]
    base = count_request(text_only)
    assert base == REQUEST_OVERHEAD_TOKENS + count_message(text_only[0]) + count_message(text_only[1])
    assert count_request(text_only, {"tools": tools, "extra_body": {"enable_thinking": True}}) > (
        base + count_text(LONG)
    )


def test_resolution_order_manual_then_learned_then_provider_type_then_fallback(calibration):
    providers = {
        "manual": {"provider_type": "qwen", "models_config": {"m": {"tokenCoefficient": 0.9}}},
        "learned": {"provider_type": "qwen"},
        "typed": {"provider_type": "qwen"},
        "plain": {"provider_type": "openai_compatible"},
        "bad": {"provider_type": "qwen", "models_config": {"m": {"tokenCoefficient": 3}}},
    }
    learned = CoefficientRow("learned:m", 0.7, 0.75, 80, 0, 1, 1, STATUS_ACTIVE, SOURCE_SAMPLES)
    calibration(MemoryStore(rows=[learned]), providers)

    assert resolve_coefficient("manual:m").value == 0.9
    assert (resolve_coefficient("learned:m").value, resolve_coefficient("learned:m", P95).value) == (0.7, 0.75)
    assert resolve_coefficient("typed:m").source == "provider_default"
    assert resolve_coefficient("typed:m").value == 0.81
    assert resolve_coefficient("plain:m").value == 1.0
    # An out-of-range manual value is ignored, not trusted.
    assert resolve_coefficient("bad:m").value == 0.81
    estimate = estimate_request([HumanMessage(LONG)], model="learned:m", kind=P95)
    assert estimate.tokens == -(-estimate.raw_tokens * 75 // 100)


class CountingStore(MemoryStore):
    """Counts coefficient table reads and can fail them."""

    def __init__(self, rows=(), fail_reads=False):
        super().__init__(rows)
        self.fail_reads = fail_reads
        self.reads = 0

    def list_coefficients(self):
        self.reads += 1
        if self.fail_reads:
            raise RuntimeError("database down")
        return super().list_coefficients()


@pytest.fixture
def fresh_boot_clock(monkeypatch):
    """time.monotonic() as seen by the cache on a host up for less than one TTL."""
    clock = SimpleNamespace(now=200.0)
    assert clock.now < CalibrationSettings().cache_ttl_seconds
    monkeypatch.setattr(coefficients_module, "time", SimpleNamespace(monotonic=lambda: clock.now))
    return clock


def test_cache_loads_on_first_get_and_after_clear_on_a_freshly_booted_host(calibration, fresh_boot_clock):
    learned = CoefficientRow("learned:m", 0.7, 0.75, 80, 0, 1, 1, STATUS_ACTIVE, SOURCE_SAMPLES)
    store = calibration(CountingStore(rows=[learned]))
    cache = CoefficientCache()

    assert cache.get("learned:m") == learned
    assert cache.get("learned:m") == learned
    assert store.reads == 1  # Fresh within the TTL.

    cache.clear()
    assert cache.get("learned:m") == learned
    assert store.reads == 2


def test_cache_backs_off_for_one_ttl_after_a_failed_read(calibration, fresh_boot_clock):
    learned = CoefficientRow("learned:m", 0.7, 0.75, 80, 0, 1, 1, STATUS_ACTIVE, SOURCE_SAMPLES)
    store = calibration(CountingStore(rows=[learned], fail_reads=True))
    cache = CoefficientCache()
    ttl = CalibrationSettings().cache_ttl_seconds

    assert cache.get("learned:m") is None
    assert store.reads == 1
    store.fail_reads = False
    fresh_boot_clock.now += ttl - 1
    assert cache.get("learned:m") is None
    assert store.reads == 1

    fresh_boot_clock.now += 1
    assert cache.get("learned:m") == learned
    assert store.reads == 2


# -- sample wiring --------------------------------------------------------


def _run(coro):
    return asyncio.run(coro)


def test_unbudgeted_call_records_one_sample_with_location(calibration):
    store = calibration(MemoryStore())
    llm = wrap_llm_with_execution_budget(Provider(_usage(3000)))

    async def call():
        set_session_context(workflow_id="wf-1", session=SimpleNamespace(node_id="outline"))
        return await llm.ainvoke([HumanMessage(LONG)])

    _run(call())
    shutdown_collector(wait=True)
    [sample] = store.samples
    assert (sample.model, sample.provider_input_tokens) == ("p:m", 3000)
    assert sample.local_tokens == count_request([HumanMessage(LONG)])
    assert (sample.workflow_id, sample.node_id) == ("wf-1", "outline")


def test_budgeted_call_reuses_reserved_count_and_failures_record_nothing(calibration):
    store = calibration(MemoryStore())
    task = WorkflowTask(task_id="t", execution_budget=parse_execution_budget(
        {"limits": {"max_total_tokens": 1_000_000}}
    ))

    async def call(provider):
        token = bind_task_execution_budget(task)
        try:
            return await wrap_llm_with_execution_budget(provider).ainvoke([HumanMessage(LONG)])
        finally:
            reset_task_execution_budget(token)

    _run(call(Provider(_usage(2500))))
    with pytest.raises(RuntimeError):
        _run(call(Provider(error=RuntimeError("provider down"))))
    # A response without provider usage is not a sample either.
    _run(call(Provider(AIMessage(content="no usage"))))
    shutdown_collector(wait=True)
    [sample] = store.samples
    assert sample.provider_input_tokens == 2500
    assert sample.local_tokens == count_request([HumanMessage(LONG)])


def test_small_calls_are_skipped_and_write_errors_never_reach_the_call(calibration):
    store = calibration(MemoryStore())
    llm = wrap_llm_with_execution_budget(Provider(_usage(40)))
    assert _run(llm.ainvoke("hi")).content == "ok"

    calibration(MemoryStore(fail=True))
    failing = wrap_llm_with_execution_budget(Provider(_usage(3000)))
    assert _run(failing.ainvoke([HumanMessage(LONG)])).content == "ok"
    shutdown_collector(wait=True)
    assert store.samples == []


# -- backfill -------------------------------------------------------------


def _session(path, session_id, *, calls, messages, model="p:m"):
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{session_id}.json").write_text(json.dumps({
        "session_id": session_id, "model_id": model, "system_prompt": "rules",
        "context": {"messages": messages}, "token_usage_calls": calls,
    }, ensure_ascii=False), encoding="utf-8")


def test_backfill_uses_only_single_call_sessions_and_task_ledgers(tmp_path):
    sessions = tmp_path / "sessions"
    single = [{"role": "user", "content": LONG}, {"role": "assistant", "content": "done"}]
    expected_local = count_request([{"role": "system", "content": "rules"}, {"role": "user", "content": LONG}])
    call = {"call_id": "s1:1", "session_id": "s1", "model_id": "p:m", "prompt_tokens": 3000,
            "usage_status": "complete", "completed_at": "2026-11-10T00:00:00+00:00"}
    _session(sessions, "s1", calls=[call], messages=single)
    _session(sessions, "multi", calls=[call, {**call, "call_id": "multi:2"}], messages=single)
    tool_round = [{"role": "user", "content": LONG},
                  {"role": "assistant", "content": "", "tool_calls": []},
                  {"role": "tool", "content": "x", "tool_call_id": "c"},
                  {"role": "assistant", "content": "done"}]
    _session(sessions, "tooly", calls=[{**call, "session_id": "tooly"}], messages=tool_round)
    # Unsaved tool definitions make provider input far exceed the local count.
    _session(sessions, "tool-schemas", calls=[{**call, "prompt_tokens": 9 * expected_local}], messages=single)
    # No ledger in the session file: the owning Task's node ledger supplies it.
    _session(sessions, "from-task", calls=[], messages=single)
    task_dir = tmp_path / "workflows" / "wf" / "tasks"
    task_dir.mkdir(parents=True)
    (task_dir / "t.json").write_text(json.dumps({"node_states": {"n": {"child_states": {"c": {
        "token_usage_calls": [{**call, "call_id": "from-task:1", "session_id": "from-task",
                               "prompt_tokens": 3300}],
    }}}}}), encoding="utf-8")

    report = backfill.collect(tmp_path, CalibrationSettings())
    assert report.sessions_used == 2
    assert sorted(report.ratios["p:m"]) == [3000 / expected_local, 3300 / expected_local]
    assert report.skipped == {"not_single_call": 1, "no_request_context": 1, "ratio_out_of_range": 1}
