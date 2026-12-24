"""等模型回复时调用 abort() 立刻结束这一轮。"""
from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk

from src.core.graph_builder import build_graph
from src.core.model_step_retry import ModelRetryAborted, run_unless_aborted
from src.session.context import set_session_context
from tests.test_checkpoint_stop import eventually
from tests.test_session_follow_ups import build, runtime

pytestmark = pytest.mark.storage


# ============================================================
# 赛跑辅助函数
# ============================================================


async def _no_leftover_tasks() -> None:
    await asyncio.sleep(0)
    assert asyncio.all_tasks() == {asyncio.current_task()}


def test_without_signal_awaits_in_the_calling_task():
    async def scenario():
        async def call(value, *, extra):
            return asyncio.current_task(), value, extra

        assert await run_unless_aborted(None, call, 1, extra=2) == (asyncio.current_task(), 1, 2)

    asyncio.run(scenario())


def test_signal_already_set_never_starts_the_call():
    async def scenario():
        started = []

        async def call():
            started.append(True)

        signal = asyncio.Event()
        signal.set()
        with pytest.raises(ModelRetryAborted):
            await run_unless_aborted(signal, call)
        assert started == []
        await _no_leftover_tasks()

    asyncio.run(scenario())


def test_finished_call_returns_its_result_or_original_error():
    async def scenario():
        error = ValueError("provider failure")

        async def succeed():
            return "answer"

        async def fail():
            raise error

        signal = asyncio.Event()
        assert await run_unless_aborted(signal, succeed) == "answer"
        with pytest.raises(ValueError) as caught:
            await run_unless_aborted(signal, fail)
        assert caught.value is error
        await _no_leftover_tasks()

    asyncio.run(scenario())


@pytest.mark.parametrize("ending", ["cancelled", "error", "result"])
def test_signal_cancels_the_call_and_waits_for_its_exit(ending):
    async def scenario():
        signal = asyncio.Event()
        exited = []

        async def call():
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await asyncio.sleep(0.01)
                exited.append(True)
                if ending == "error":
                    raise RuntimeError("cleanup failure")
                if ending == "result":
                    return "too late"
                raise

        task = asyncio.create_task(run_unless_aborted(signal, call))
        await asyncio.sleep(0.01)
        signal.set()
        with pytest.raises(ModelRetryAborted):
            await task
        assert exited == [True]
        await _no_leftover_tasks()

    asyncio.run(scenario())


def test_call_finishing_together_with_the_signal_wins():
    async def scenario():
        signal, release = asyncio.Event(), asyncio.Event()

        async def call():
            await release.wait()
            return "answer"

        task = asyncio.create_task(run_unless_aborted(signal, call))
        await asyncio.sleep(0.01)
        release.set()
        signal.set()
        assert await task == "answer"
        await _no_leftover_tasks()

    asyncio.run(scenario())


def test_call_noticing_the_stop_itself_does_not_leak_a_cancellation():
    async def scenario():
        signal, release = asyncio.Event(), asyncio.Event()

        async def call():
            await release.wait()
            raise asyncio.CancelledError

        task = asyncio.create_task(run_unless_aborted(signal, call))
        await asyncio.sleep(0.01)
        release.set()
        signal.set()
        with pytest.raises(ModelRetryAborted):
            await task
        await _no_leftover_tasks()

    asyncio.run(scenario())


@pytest.mark.parametrize("signalled", [False, True])
def test_outer_cancellation_is_forwarded_and_wins_over_the_signal(signalled):
    async def scenario():
        signal = asyncio.Event()
        cancels = []

        async def call():
            while True:
                try:
                    await asyncio.sleep(0.01 if cancels else 60)
                    raise asyncio.CancelledError
                except asyncio.CancelledError:
                    cancels.append(True)
                    if len(cancels) > signalled:
                        raise

        task = asyncio.create_task(run_unless_aborted(signal, call))
        await asyncio.sleep(0.01)
        if signalled:
            signal.set()
            while not cancels:
                await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()
        assert len(cancels) == 1 + signalled
        await _no_leftover_tasks()

    asyncio.run(scenario())


# ============================================================
# 会话
# ============================================================


class HeldModel(BaseChatModel):
    """先吐出 partial，之后在 release 之前不再产出内容，并记下调用怎样结束。"""

    release: Any
    started: Any
    endings: list = []
    partial: list = []
    cleanup_seconds: float = 0

    @property
    def _llm_type(self) -> str:
        return "held-model"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise AssertionError("Expected async streaming path")

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        for text in self.partial:
            yield ChatGenerationChunk(message=AIMessageChunk(content=text))
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            await asyncio.sleep(self.cleanup_seconds)
            self.endings.append("cancelled")
            raise
        self.endings.append("finished")
        yield ChatGenerationChunk(message=AIMessageChunk(content="answer"))


def _held_session(**options):
    session, _ = build()
    model = HeldModel(release=asyncio.Event(), started=asyncio.Event(), endings=[], **options)
    session.setup_graph(model, [])
    return session, model


@pytest.mark.parametrize("backend", ["off", "sqlite"])
@pytest.mark.parametrize("session_type", ["main", "sub"])
def test_abort_while_waiting_for_the_model_ends_the_turn(monkeypatch, tmp_path, backend, session_type):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            session, model = _held_session()
            session.session_type = session_type
            events = []

            async def capture(event):
                events.append(event)

            turn = asyncio.create_task(session.send_message("question", capture))
            await asyncio.wait_for(model.started.wait(), 5)
            started = time.monotonic()
            await session.abort()
            assert await asyncio.wait_for(turn, 2) == ""
            assert time.monotonic() - started < 2

            assert model.endings == ["cancelled"]
            assert session.record == []
            assert not any(isinstance(message, HumanMessage) for message in session.lc_messages)
            assert session.status == ("running" if session_type == "main" else "completed")
            assert session.failed_turn is None and session.last_error is None
            assert [event["outcome"] for event in events if event["type"] == "stream_end"] == ["cancelled"]
            assert not session.invocation_active
            # 已经开始的那次调用仍要进账本，且只记一次，没有输出用量。
            usage = session.get_token_usage_calls()
            assert len(usage) == 1 and not usage[0]["completion_tokens"]
            run = session._checkpoint_run
            if backend == "off":
                assert run is None
            else:
                assert run.async_work == {} and run.reason is None
                assert session.session_checkpoint["abandoned"] is True

            # 停止信号只对那一轮有效。
            model.release.set()
            assert await asyncio.wait_for(session.send_message("again", capture), 5) == "answer"
            assert model.endings == ["cancelled", "finished"]

    asyncio.run(scenario())


def _assert_stopped_without_failure(session, model, events):
    assert model.endings == ["cancelled"]
    assert session.record == []
    assert not any(isinstance(message, HumanMessage) for message in session.lc_messages)
    assert session.status == "running"
    assert session.failed_turn is None and session.last_error is None
    assert not any(event["type"] == "error" for event in events)
    assert [event["outcome"] for event in events if event["type"] == "stream_end"] == ["cancelled"]
    # 模型没有报告用量，已收到的片段不折算成输出用量。
    usage = session.get_token_usage_calls()
    assert len(usage) == 1 and not usage[0]["completion_tokens"]
    if session._checkpoint_run is not None:
        assert session._checkpoint_run.async_work == {} and session._checkpoint_run.reason is None
        assert session.session_checkpoint["abandoned"] is True


@pytest.mark.parametrize("backend", ["off", "sqlite"])
def test_abort_after_partial_output_ends_the_turn(monkeypatch, tmp_path, backend):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            session, model = _held_session(partial=["half"])
            events = []
            shown = asyncio.Event()

            async def capture(event):
                events.append(event)
                if event["type"] == "token":
                    shown.set()

            turn = asyncio.create_task(session.send_message("question", capture))
            await asyncio.wait_for(model.started.wait(), 5)
            await asyncio.wait_for(shown.wait(), 5)
            await asyncio.sleep(0.05)
            await session.abort()
            assert await asyncio.wait_for(turn, 2) == ""
            assert [event["content"] for event in events if event["type"] == "token"] == ["half"]
            _assert_stopped_without_failure(session, model, events)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["off", "sqlite"])
def test_abort_while_the_turn_loop_is_behind_the_graph(monkeypatch, tmp_path, backend):
    """主循环还在处理较早的事件时，图任务已经以停止结束；关闭事件流会再次抛出它。"""
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            session, model = _held_session(partial=["one", "two"])
            events = []
            blocked, unblock = asyncio.Event(), asyncio.Event()

            async def capture(event):
                events.append(event)
                if event["type"] == "token" and not blocked.is_set():
                    blocked.set()
                    await unblock.wait()

            turn = asyncio.create_task(session.send_message("question", capture))
            await asyncio.wait_for(blocked.wait(), 5)
            await asyncio.wait_for(model.started.wait(), 5)
            await session.abort()
            await eventually(lambda: model.endings)
            await asyncio.sleep(0.1)  # 让图任务结束
            assert not turn.done()
            unblock.set()
            assert await asyncio.wait_for(turn, 2) == ""
            assert [event["content"] for event in events if event["type"] == "token"] == ["one"]
            _assert_stopped_without_failure(session, model, events)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_abort_waits_for_the_managed_model_call_to_exit(monkeypatch, tmp_path, backend):
    """run_managed_async 不等被取消的调用退出；没等到就收尾会记成 execution_failed。"""
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            session, model = _held_session(cleanup_seconds=0.1)
            at_rollback = []
            original_rollback = session._rollback_on_error

            async def observe_rollback(**kwargs):
                run = session._checkpoint_run
                at_rollback.append((list(model.endings), dict(run.async_work), run.reason))
                await original_rollback(**kwargs)

            session._rollback_on_error = observe_rollback
            turn = asyncio.create_task(session.send_message("question"))
            await asyncio.wait_for(model.started.wait(), 5)
            await session.abort()
            assert await asyncio.wait_for(turn, 2) == ""
            assert at_rollback == [(["cancelled"], {}, None)]
            run = session._checkpoint_run
            assert run.async_work == {} and run.reason is None and run.control_state == "idle"

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["off", "sqlite"])
def test_abort_before_the_request_sends_nothing(monkeypatch, tmp_path, backend):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            session, model = _held_session()

            async def abort_at_the_last_step(*args, **kwargs):
                await session.abort()
                return await run_unless_aborted(*args, **kwargs)

            monkeypatch.setattr("src.core.model_step_retry.run_unless_aborted", abort_at_the_last_step)

            async def unexpected(*args, **kwargs):
                raise AssertionError("request must not be sent")

            monkeypatch.setattr("src.core.tool_execution.run_managed_async", unexpected)
            assert await asyncio.wait_for(session.send_message("question"), 2) == ""
            assert not model.started.is_set()
            assert session.record == []
            assert session.get_token_usage_calls() == []

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_checkpoint_stop_while_waiting_stays_a_task_cancellation(monkeypatch, tmp_path, backend):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            session, model = _held_session()
            rollbacks = []
            original_rollback = session._rollback_on_error

            async def observe_rollback(**kwargs):
                rollbacks.append(kwargs)
                await original_rollback(**kwargs)

            session._rollback_on_error = observe_rollback
            turn = asyncio.create_task(session.send_message("question"))
            await asyncio.wait_for(model.started.wait(), 5)
            result = await session.stop_checkpoint()
            assert result["control_state"] == "stopping"
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(turn, 5)
            assert model.endings == ["cancelled"]
            assert rollbacks == []
            assert not session._abort_requested and not session._model_wait_abort_event.is_set()
            run = session._checkpoint_run
            assert run.async_work == {}
            assert (run.control_state, run.reason) == ("stopped", "user_stop")
            # 停在检查点上的输入保留，可以继续。
            assert [entry["content"] for entry in session.record] == ["question"]
            assert not session.session_checkpoint.get("abandoned")

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["off", "sqlite"])
def test_withdrawn_termination_does_not_interrupt_the_model(monkeypatch, tmp_path, backend):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            session, model = _held_session()
            turn = asyncio.create_task(session.send_message("question"))
            await asyncio.wait_for(model.started.wait(), 5)

            # unload_idle_sessions 发现会话正在跑一轮时这样撤销封存。
            session.request_termination()
            await asyncio.sleep(0.05)
            session._termination_requested = False
            session._abort_requested = False
            assert session._abort_event.is_set()
            assert not turn.done() and model.endings == []

            model.release.set()
            assert await asyncio.wait_for(turn, 5) == "answer"
            assert model.endings == ["finished"]

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["off", "sqlite"])
def test_task_cancellation_while_waiting_stays_a_cancellation(monkeypatch, tmp_path, backend):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            # 没有检查点时，取消要等模型调用收尾完才抛出。
            session, model = _held_session(cleanup_seconds=0.1 if backend == "off" else 0)
            turn = asyncio.create_task(session.send_message("question"))
            await asyncio.wait_for(model.started.wait(), 5)
            turn.cancel()
            with pytest.raises(asyncio.CancelledError):
                await turn
            assert model.endings == ["cancelled"]
            if backend != "off":
                assert session._checkpoint_run.async_work == {}

    asyncio.run(scenario())


def test_compressor_model_call_ignores_the_signal(monkeypatch, tmp_path):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, "off"):
            session, model = build([AIMessage(content="answer")])
            set_session_context(session=session, session_id=session.session_id)
            await session.abort()
            result = await build_graph(model, [], checkpointed=False).compile().ainvoke({
                "messages": [HumanMessage(content="compress")], "session_id": session.session_id,
                "agent_type": "compressor", "remaining_rounds": 1, "metadata": {},
            })
            assert result["messages"][-1].content == "answer"

    asyncio.run(scenario())
