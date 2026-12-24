"""节点级模型重试的每次尝试都先记录用量再开始下一次。"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest
from langchain_core.messages import AIMessage

from src.agent.session import AgentSession
from src.core.model_call_metering import wrap_llm_with_model_call_metering
from src.core.model_step_retry import (
    ModelStepRetryPolicy,
    override_model_retry_runtime,
)
from src.session.context import _session_ctx
from tests.conversation_feed_helpers import (
    ScriptedAsyncModel,
    SessionDriver,
    install_sqlite_checkpoint,
    isolate_sessions_dir,
    service_unavailable_error,
    sqlite_checkpoint_saver,
)
from tests.model_timeout_harness import bind_meter


@pytest.fixture(autouse=True)
def _reset_context_and_meters():
    token = _session_ctx.set({})
    yield
    _session_ctx.reset(token)
    bind_meter()


class _OrderedMeter:
    def __init__(self, model):
        self.model = model
        self.log: list[tuple[int, str]] = []

    async def report(self, usage):
        # How many attempts the provider has seen when this one is recorded.
        self.log.append((self.model.position, usage.status))


async def _run_turn(monkeypatch, tmp_path, steps, *, policy):
    async with sqlite_checkpoint_saver(tmp_path) as saver:
        install_sqlite_checkpoint(monkeypatch, saver)
        model = ScriptedAsyncModel(steps=steps)
        wrap_llm_with_model_call_metering(model)
        meter = _OrderedMeter(model)
        bind_meter(meter)
        isolate_sessions_dir(monkeypatch, tmp_path)
        session = AgentSession(session_id="main-1", session_type="main", agent_type="main")
        session.setup_graph(model, [])
        driver = SessionDriver(session)
        elapsed = {"now": 0.0}

        async def advance(delay: float, _abort_event) -> bool:
            elapsed["now"] += delay
            return False

        error: BaseException | None = None
        with override_model_retry_runtime(
            policy=policy,
            clock=lambda: elapsed["now"],
            now_utc=lambda: datetime(2026, 12, 19, tzinfo=timezone.utc),
            sleep=advance,
        ):
            try:
                await driver.invoke("重试测试")
            except Exception as exc:
                error = exc
        return driver.events, error, meter.log, model


def test_main_session_records_each_attempt_before_the_next(monkeypatch, tmp_path):
    steps = [service_unavailable_error(), service_unavailable_error(), AIMessage(content="第三次成功")]
    events, error, log, model = asyncio.run(_run_turn(
        monkeypatch, tmp_path, steps,
        policy=ModelStepRetryPolicy(budget_seconds=900, initial_delay=1, max_delay=30, jitter=0.0),
    ))
    assert error is None
    assert model.position == 3

    phases = [(e["phase"], e["attempt"]) for e in events if e["type"] == "model_retry"]
    assert phases == [("waiting", 1), ("resumed", 1), ("waiting", 2), ("resumed", 2)]
    assert [e["reason"] for e in events if e["type"] == "model_retry"] == ["service_unavailable"] * 4

    # Every attempt is recorded before the next one starts.
    assert log == [(1, "failed"), (2, "failed"), (3, "completed")]
    chain_end = next(e for e in events if e["type"] == "chain_end")
    assert chain_end["outcome"] == "completed"
    assert chain_end["turn_failures"] == []


def test_main_session_fails_finally_when_the_budget_runs_out(monkeypatch, tmp_path):
    steps = [service_unavailable_error() for _ in range(8)]
    events, error, log, model = asyncio.run(_run_turn(
        monkeypatch, tmp_path, steps,
        policy=ModelStepRetryPolicy(budget_seconds=3, initial_delay=1, max_delay=30, jitter=0.0),
    ))
    assert error is not None
    waiting = [e for e in events if e["type"] == "model_retry" and e["phase"] == "waiting"]
    assert len(waiting) >= 1
    assert len(log) == model.position == len(waiting) + 1
    assert log == [(attempt, "failed") for attempt in range(1, len(log) + 1)]

    terminal = [e for e in events if e["type"] == "error"]
    assert len(terminal) == 1
    [marker] = terminal[0]["turn_failures"]
    assert marker["error"]["code"] == terminal[0]["code"]
    chain_end = next(e for e in events if e["type"] == "chain_end")
    assert chain_end["outcome"] == "failed"
    assert chain_end["turn_failures"] == [marker]
