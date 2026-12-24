"""Real create_llm and Session/LangGraph attempts over a loopback fixture."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from src.agent.definition import AgentDefinition
from src.agent.session import AgentSession, _persistence_manager
from src.agent.session_manager import SessionManager
from src.compression.checker import CompressionDecision, CompressionStrategy
from src.compression.config import get_compression_config_manager
from src.compression.scheduler import get_compression_scheduler
from src.core.llm_client import create_llm
from src.core.model_call_metering import (
    _AttemptUsageCallback,
    active_model_usage_observer,
)
from src.core.model_manager import ModelManager
from src.core.openai_usage_adapter import UsageSafeChatOpenAI
from tests.usage_http_fixture import LocalUsageServer

_MODES = (
    "bad-sse",
    "done",
    "dup",
    "zero",
    "retry",
    "compress-retry",
    "tools",
    "delay",
    "normal",
    "beta-snapshot",
    "beta-zero",
    "beta-blank",
    "beta-empty",
    "beta-partial",
    "beta-illegal",
    "beta-zero-after",
    "beta-tools",
)

_JSON_PARAMS = {"response_format": {"type": "json_object"}}


class _QuietChecker:
    def pre_check(self, **_kwargs):
        return CompressionDecision(CompressionStrategy.NONE, "skip")

    def full_check(self, **_kwargs):
        return CompressionDecision(CompressionStrategy.NONE, "skip")

    def error_check(self, *_args, **_kwargs):
        return CompressionDecision(CompressionStrategy.NONE, "skip")

    def hard_limit_exceeded(self, **_kwargs):
        return False

    def get_context_stats(self, *_args, **_kwargs):
        return {"max_tokens": 128000}


class _FullChecker(_QuietChecker):
    def pre_check(self, **_kwargs):
        return CompressionDecision(CompressionStrategy.FULL, "test full compact")


class _NoScheduler:
    async def execute(self, **_kwargs):
        raise AssertionError("this test did not expect compression")


@pytest.fixture(scope="module")
def usage_server():
    server = LocalUsageServer()
    server.start()
    yield server
    asyncio.run(server.close_clients())
    server.stop()


@pytest.fixture
def usage_http(usage_server):
    usage_server.reset()
    yield usage_server


@pytest.fixture(autouse=True)
def _quiet_model_hooks(monkeypatch):
    monkeypatch.setattr("src.config.USER_MESSAGE_INJECTION_ENABLED", False)
    monkeypatch.setattr("src.agent.session.get_compression_checker", lambda: _QuietChecker())
    monkeypatch.setattr("src.compression.checker.get_compression_checker", lambda: _QuietChecker())
    monkeypatch.setattr("src.agent.session.get_compression_scheduler", lambda: _NoScheduler())
    yield


def _install_manager(tmp_path, monkeypatch, base_url, *, max_retries=0, delays=None):
    path = tmp_path / "models_config.json"
    document = {
        "default_params": {},
        "retry": {"max_retries": max_retries, "delays": list(delays or [])},
        "providers": {
            "local": {
                "provider_type": "openai_compatible",
                "name": "Local fixture",
                "api_key": "local-fixture-only",
                "base_url": base_url,
                "models": [f"fake-{mode}" for mode in _MODES],
                "maxContextTokens": 128000,
            }
        },
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    manager = ModelManager(str(path))
    monkeypatch.setattr("src.core.model_manager._model_manager", manager)
    return manager


def _rows(session):
    return session.get_token_usage_calls()


def _run_ids(session):
    return [row.get("run_id") for row in _rows(session)]


async def _drive(
    server,
    tmp_path,
    monkeypatch,
    mode,
    *,
    max_rounds=1,
    max_retries=0,
    delays=None,
    provider_retries=False,
    sdk_max_retries=None,
    tools=None,
    compress=False,
    cancel=False,
    persist_session=False,
    model_params=None,
):
    _install_manager(
        tmp_path,
        monkeypatch,
        server.base_url,
        max_retries=max_retries,
        delays=delays,
    )
    if compress:
        monkeypatch.setattr("src.agent.session.get_compression_checker", lambda: _FullChecker())
        monkeypatch.setattr("src.compression.checker.get_compression_checker", lambda: _FullChecker())
        monkeypatch.setattr("src.compression.scheduler._compression_scheduler", None)
        monkeypatch.setattr("src.agent.session.get_compression_scheduler", get_compression_scheduler)

        def _full_compact_config():
            return {
                "keepRecentTokens": 1,
                "maxRetryCount": 1,
                "summaryTokenBudget": 4096,
            }

        monkeypatch.setattr(
            "src.compression.config.CompressionConfigManager.get_full_compact_config",
            lambda _self: _full_compact_config(),
        )
        # test_compression_pipeline patches the process-wide manager instance.
        # pytest then stores the original bound method on that instance, which
        # hides a later class patch. FullCompact would keep the file's 5120
        # token window and skip the summary request. Patch the instance too.
        monkeypatch.setattr(
            get_compression_config_manager(),
            "get_full_compact_config",
            lambda: _full_compact_config(),
        )

        async def _no_snapshot(self, *args, **kwargs):  # noqa: ANN001
            return ""

        monkeypatch.setattr(
            "src.compression.transcript.TranscriptSaver.save_snapshot",
            _no_snapshot,
        )
    model_id = f"local:fake-{mode}"
    options = {"provider_retries_enabled": provider_retries}
    if sdk_max_retries is not None:
        options["max_retries"] = sdk_max_retries
    llm = create_llm(model_override=model_id, model_params=model_params, **options)
    server.track(llm)
    session = AgentSession(
        session_id=f"usage-{mode}",
        session_type="sub",
        agent_type="default",
        system_prompt="Local fixture.",
    )
    session.model_id = model_id

    async def _no_save(*_args, **_kwargs):
        return None

    if persist_session:
        monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path)
    else:
        session.async_save = _no_save
    session.lc_messages.append(HumanMessage(content="earlier user context for compact"))
    session.lc_messages.append(AIMessage(content="earlier assistant context for compact"))
    session.setup_graph(llm=llm, tools=list(tools or []))
    seen = {}

    async def _invoke():
        try:
            return await session.send_message("fixture", max_rounds=max_rounds)
        finally:
            seen["observer"] = active_model_usage_observer()

    try:
        if cancel:
            work = asyncio.create_task(_invoke())
            accepted = await asyncio.to_thread(server.started.wait, 3)
            assert accepted, "provider request was not observed before cancel"
            work.cancel()
            with pytest.raises(asyncio.CancelledError):
                await work
        else:
            try:
                await _invoke()
            except Exception as exc:
                seen["error"] = exc
        return session, seen
    finally:
        _persistence_manager.unregister(session.session_id)


def test_attempt_callback_learns_run_id_before_tokens():
    callback = _AttemptUsageCallback()
    callback.on_chat_model_start({}, [[]], run_id="run-start")
    assert callback.run_id == "run-start"
    callback.on_llm_start({}, ["prompt"], run_id="run-llm")
    assert callback.run_id == "run-llm"
    callback.on_llm_error(RuntimeError("before token"), run_id="run-error", response=object())
    assert callback.run_id == "run-error"
    assert callback.metadata() is None


def test_bad_sse_before_first_token_records_one_usage_row(usage_http, tmp_path, monkeypatch):
    session, seen = asyncio.run(_drive(usage_http, tmp_path, monkeypatch, "bad-sse"))
    assert len(usage_http.snapshot()) == 1
    assert len(_rows(session)) == 1
    row = _rows(session)[0]
    assert row["run_id"]
    assert row["usage_status"] == "incomplete"
    assert row["missing_usage_fields"] == ["prompt_tokens", "completion_tokens"]
    assert session.get_cumulative_token_usage() == {}
    assert seen["observer"] is None
    assert isinstance(seen.get("error"), Exception)


def test_done_only_stream_records_one_incomplete_row(usage_http, tmp_path, monkeypatch):
    session, seen = asyncio.run(_drive(usage_http, tmp_path, monkeypatch, "done"))
    assert len(usage_http.snapshot()) == 1
    assert len(_rows(session)) == 1
    row = _rows(session)[0]
    assert row["run_id"]
    assert row["usage_status"] == "incomplete"
    assert session.get_cumulative_token_usage() == {}
    assert seen["observer"] is None


def test_cancel_before_first_token_records_one_usage_row(usage_http, tmp_path, monkeypatch):
    session, seen = asyncio.run(_drive(
        usage_http, tmp_path, monkeypatch, "delay", cancel=True,
    ))
    assert usage_http.snapshot() == [{"mode": "delay", "stream": True}]
    assert len(_rows(session)) == 1
    row = _rows(session)[0]
    assert row["run_id"]
    assert row["usage_status"] == "incomplete"
    assert session.get_cumulative_token_usage() == {}
    assert seen["observer"] is None


def test_duplicate_usage_frames_record_one_snapshot(usage_http, tmp_path, monkeypatch):
    session, seen = asyncio.run(_drive(usage_http, tmp_path, monkeypatch, "dup"))
    assert len(usage_http.snapshot()) == 1
    assert len(_rows(session)) == 1
    row = _rows(session)[0]
    assert (row["prompt_tokens"], row["completion_tokens"], row["cached_tokens"]) == (16956, 71, 4)
    assert row["usage_status"] == "complete"
    cumulative = session.get_cumulative_token_usage()["local:fake-dup"]
    assert cumulative["prompt_tokens"] == 16956
    assert cumulative["completion_tokens"] == 71
    assert cumulative["cached_tokens"] == 4
    assert cumulative["call_count"] == 1
    assistants = [item["content"] for item in session.record if item["type"] == "assistant"]
    assert assistants == ["usage"]
    assert seen["observer"] is None


@pytest.mark.parametrize("backend", ["sqlite"])
def test_checkpoint_duplicate_usage_frames_keep_one_native_snapshot(usage_http, tmp_path, monkeypatch, backend):
    from tests.test_session_checkpoint import install_saver, native_saver
    import src.agent.checkpoint_turns as checkpoint_turns
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            before_delete = []
            acknowledge = checkpoint_turns.acknowledge_turn_result
            async def observe(session, **kwargs):
                snapshot = await session._checkpoint_snapshot()
                assert snapshot.values["session_usage"]["token_usage_calls"] == _rows(session)
                assert snapshot.values["session_usage"]["token_usage_cumulative"] == session.get_cumulative_token_usage()
                before_delete.append(session.checkpoint_usage_snapshot())
                return await acknowledge(session, **kwargs)
            monkeypatch.setattr(checkpoint_turns, "acknowledge_turn_result", observe)
            session, seen = await _drive(usage_http, tmp_path, monkeypatch, "dup", persist_session=True)
            assert seen.get("error") is None
            assert len(usage_http.snapshot()) == 1
            assert len(_rows(session)) == session._llm_call_count == 1
            row = _rows(session)[0]
            assert (row["prompt_tokens"], row["completion_tokens"], row["cached_tokens"]) == (16956, 71, 4)
            cumulative = session.get_cumulative_token_usage()["local:fake-dup"]
            assert (cumulative["prompt_tokens"], cumulative["completion_tokens"], cumulative["cached_tokens"], cumulative["call_count"]) == (16956, 71, 4, 1)
            before = session.checkpoint_usage_snapshot()
            assert before_delete == [before]
            assert checkpoint_turns.result_saved(session)
            assert await saver.aget_tuple(session._checkpoint_config()) is None
            cold = AgentSession.load(session.session_id)
            assert cold.checkpoint_usage_snapshot() == before
            await session.refresh_checkpoint_projection()
            assert session.checkpoint_usage_snapshot() == before
            assert len(usage_http.snapshot()) == 1
            assert seen["observer"] is None
    asyncio.run(scenario())


def test_real_zero_stays_in_cumulative(usage_http, tmp_path, monkeypatch):
    session, _seen = asyncio.run(_drive(usage_http, tmp_path, monkeypatch, "zero"))
    assert len(_rows(session)) == 1
    row = _rows(session)[0]
    assert row["usage_status"] == "complete"
    assert row["missing_usage_fields"] == []
    assert (row["prompt_tokens"], row["completion_tokens"], row["cached_tokens"]) == (0, 0, 0)
    cumulative = session.get_cumulative_token_usage()["local:fake-zero"]
    assert cumulative["call_count"] == 1
    assert (cumulative["prompt_tokens"], cumulative["completion_tokens"], cumulative["total_tokens"]) == (0, 0, 0)


def test_retry_after_failure_keeps_separate_run_ids(usage_http, tmp_path, monkeypatch):
    session, seen = asyncio.run(_drive(
        usage_http,
        tmp_path,
        monkeypatch,
        "retry",
        max_retries=1,
        delays=[0],
        provider_retries=True,
        sdk_max_retries=0,
    ))
    assert len(usage_http.snapshot()) == 2
    rows = _rows(session)
    assert len(rows) == 2
    assert len(set(_run_ids(session))) == 2
    assert all(_run_ids(session))
    assert rows[0]["usage_status"] == "incomplete"
    assert rows[1]["usage_status"] == "complete"
    assert (rows[1]["prompt_tokens"], rows[1]["completion_tokens"]) == (5, 2)
    assistants = [item["content"] for item in session.record if item["type"] == "assistant"]
    assert assistants == ["retried"]
    assert seen["observer"] is None
    assert "error" not in seen


def test_compression_failure_then_success_and_following_model_stay_separate(
    usage_http, tmp_path, monkeypatch,
):
    session, seen = asyncio.run(_drive(
        usage_http, tmp_path, monkeypatch, "compress-retry", compress=True,
    ))
    assert [item["stream"] for item in usage_http.snapshot()] == [True, True, True]
    rows = _rows(session)
    assert len(rows) == 3
    assert len(set(_run_ids(session))) == 3
    assert all(_run_ids(session))
    assert rows[0]["usage_status"] == "incomplete"
    assert rows[0]["missing_usage_fields"] == ["prompt_tokens", "completion_tokens"]
    assert (rows[1]["prompt_tokens"], rows[1]["completion_tokens"]) == (11, 4)
    assert rows[1]["usage_status"] == "complete"
    assert (rows[2]["prompt_tokens"], rows[2]["completion_tokens"]) == (3, 1)
    assert rows[2]["usage_status"] == "complete"
    assistants = [item["content"] for item in session.record if item["type"] == "assistant"]
    assert assistants.count("after-summary") == 1
    cumulative = session.get_cumulative_token_usage()["local:fake-compress-retry"]
    assert cumulative["call_count"] == 2
    assert cumulative["prompt_tokens"] == 14
    assert seen["observer"] is None


def test_tool_call_is_routed_once_after_observer_record(usage_http, tmp_path, monkeypatch):
    invoked = []

    @tool
    def lookup_note(name: str) -> str:
        """Read one local note by name."""
        invoked.append(name)
        return f"note:{name}"

    session, seen = asyncio.run(_drive(
        usage_http,
        tmp_path,
        monkeypatch,
        "tools",
        max_rounds=3,
        tools=[lookup_note],
    ))
    assert [item["stream"] for item in usage_http.snapshot()] == [True, True]
    assert invoked == ["demo"]
    rows = _rows(session)
    assert len(rows) == 2
    assert len(set(_run_ids(session))) == 2
    assert (rows[0]["prompt_tokens"], rows[0]["completion_tokens"]) == (7, 2)
    assert (rows[1]["prompt_tokens"], rows[1]["completion_tokens"]) == (3, 1)
    tool_rows = [item for item in session.record if item.get("type") == "tool"]
    assert len(tool_rows) == 1
    assistants = [item["content"] for item in session.record if item["type"] == "assistant"]
    assert assistants.count("after-tool") == 1
    assert seen["observer"] is None


def test_cancel_before_streaming_compression_records_one_row(
    usage_http, tmp_path, monkeypatch,
):
    session, seen = asyncio.run(_drive(
        usage_http, tmp_path, monkeypatch, "delay", compress=True, cancel=True,
    ))
    assert usage_http.snapshot() == [{"mode": "delay", "stream": True}]
    assert len(_rows(session)) == 1
    row = _rows(session)[0]
    assert row["run_id"]
    assert row["usage_status"] == "incomplete"
    assert session.get_cumulative_token_usage() == {}
    assert seen["observer"] is None


def _local_chat(cls):
    return cls(
        model="local-fixture",
        api_key="local-fixture-only",
        base_url="http://127.0.0.1:9/v1",
    )


def _beta_event(usage):
    return {
        "type": "chunk",
        "chunk": {
            "id": "chatcmpl-local",
            "model": "local-fixture",
            "choices": [{
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "content": "{\"ok\":true}",
                    "reasoning_content": "local-note",
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_lookup",
                        "type": "function",
                        "function": {"name": "lookup_note", "arguments": "{\"name\":\"demo\"}"},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": usage,
        },
        "snapshot": {"usage": None},
    }


def _convert(model, event):
    return model._convert_chunk_to_generation_chunk(event, AIMessageChunk, {})


def test_beta_chunk_promotes_valid_usage_without_mutating_the_event():
    usage = {
        "prompt_tokens": 11,
        "completion_tokens": 4,
        "total_tokens": 15,
        "prompt_tokens_details": {"cached_tokens": 1},
        "completion_tokens_details": {"reasoning_tokens": 2},
    }
    event = _beta_event(usage)
    before = json.dumps(event, sort_keys=True)
    parent_event = json.loads(before)
    parent_event["usage"] = dict(usage)
    parent = _convert(_local_chat(ChatOpenAI), parent_event)
    child = _convert(_local_chat(UsageSafeChatOpenAI), event)
    assert json.dumps(event, sort_keys=True) == before
    assert "usage" not in event
    assert child.message.content == parent.message.content == "{\"ok\":true}"
    assert child.message.additional_kwargs.get("reasoning_content") == "local-note"
    assert child.message.tool_call_chunks == parent.message.tool_call_chunks
    assert child.message.usage_metadata["input_tokens"] == 11
    assert child.message.usage_metadata["output_tokens"] == 4
    assert child.message.usage_metadata["output_token_details"]["reasoning"] == 2
    assert child.message.usage_metadata["input_token_details"]["cache_read"] == 1
    plain = _convert(_local_chat(ChatOpenAI), event)
    assert plain.message.usage_metadata is None


# Absent and empty usage, either missing count, invalid/bool/negative/fractional
# counts, and an invalid total each must keep the upstream shape unpromoted.
@pytest.mark.parametrize("usage", [
    None,
    {},
    {"prompt_tokens": 9},
    {"completion_tokens": 4},
    {"prompt_tokens": "bad", "completion_tokens": 4},
    {"prompt_tokens": True, "completion_tokens": 4},
    {"prompt_tokens": -1, "completion_tokens": 4},
    {"prompt_tokens": 11.5, "completion_tokens": 4},
    {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": "bad"},
])
def test_incomplete_beta_usage_is_not_promoted(usage):
    event = _beta_event(usage)
    before = json.dumps(event, sort_keys=True)
    child = _convert(_local_chat(UsageSafeChatOpenAI), event)
    parent = _convert(_local_chat(ChatOpenAI), json.loads(before))
    assert json.dumps(event, sort_keys=True) == before
    assert child.message.usage_metadata is None
    assert parent.message.usage_metadata is None
    assert child.message.content == parent.message.content


def test_legal_zero_beta_usage_is_promoted():
    event = _beta_event({
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    })
    child = _convert(_local_chat(UsageSafeChatOpenAI), event)
    assert child.message.usage_metadata["input_tokens"] == 0
    assert child.message.usage_metadata["output_tokens"] == 0
    assert child.message.usage_metadata["total_tokens"] == 0


def test_non_beta_chunk_delegates_unchanged():
    event = {
        "id": "chatcmpl-local",
        "choices": [{
            "index": 0,
            "delta": {"role": "assistant", "content": "plain"},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    }
    before = json.dumps(event, sort_keys=True)
    parent = _convert(_local_chat(ChatOpenAI), json.loads(before))
    child = _convert(_local_chat(UsageSafeChatOpenAI), event)
    assert json.dumps(event, sort_keys=True) == before
    assert child.message.content == parent.message.content == "plain"
    assert child.message.usage_metadata == parent.message.usage_metadata
    assert child.message.usage_metadata["input_tokens"] == 3


def _install_format(tmp_path, monkeypatch, provider_type, model_name):
    path = tmp_path / "models_config.json"
    path.write_text(json.dumps({
        "default_params": {},
        "retry": {"max_retries": 0, "delays": []},
        "providers": {
            "local": {
                "provider_type": provider_type,
                "name": "Local fixture",
                "api_key": "local-fixture-only",
                "base_url": "http://127.0.0.1:9/v1",
                "models": [model_name],
                "maxContextTokens": 128000,
            }
        },
    }), encoding="utf-8")
    from src.core.model_manager import ModelManager
    monkeypatch.setattr(
        "src.core.model_manager._model_manager",
        ModelManager(str(path)),
    )


def test_factory_uses_adapter_for_openai_and_leaves_anthropic_unchanged(tmp_path, monkeypatch):
    _install_format(tmp_path, monkeypatch, "openai_compatible", "fake-normal")
    chat = create_llm(model_override="local:fake-normal", provider_retries_enabled=False)
    assert isinstance(chat, UsageSafeChatOpenAI)

    _install_format(tmp_path, monkeypatch, "openai", "fake-responses")
    responses = create_llm(model_override="local:fake-responses", provider_retries_enabled=False)
    assert isinstance(responses, UsageSafeChatOpenAI)
    assert responses.use_responses_api is True

    _install_format(tmp_path, monkeypatch, "anthropic", "fake-anthropic")
    anthropic = create_llm(model_override="local:fake-anthropic", provider_retries_enabled=False)
    assert isinstance(anthropic, ChatAnthropic)
    assert not isinstance(anthropic, UsageSafeChatOpenAI)


def _assert_snapshot_row(session, mode):
    assert len(_rows(session)) == 1
    row = _rows(session)[0]
    assert row["usage_status"] == "complete"
    assert row["missing_usage_fields"] == []
    assert (
        row["prompt_tokens"],
        row["completion_tokens"],
        row["cached_tokens"],
        row["reasoning_tokens"],
    ) == (11, 4, 1, 2)
    cumulative = session.get_cumulative_token_usage()[f"local:fake-{mode}"]
    assert (
        cumulative["prompt_tokens"],
        cumulative["completion_tokens"],
        cumulative["call_count"],
    ) == (11, 4, 1)
    assistants = [item for item in session.record if item["type"] == "assistant"]
    assert [item["content"] for item in assistants] == ['{"ok":true}']
    assert assistants[0]["reasoning_content"] == "local-note"
    return row


def test_non_json_repeated_snapshot_stays_single(usage_http, tmp_path, monkeypatch):
    session, seen = asyncio.run(_drive(usage_http, tmp_path, monkeypatch, "beta-snapshot"))
    assert usage_http.snapshot() == [{"mode": "beta-snapshot", "stream": True}]
    _assert_snapshot_row(session, "beta-snapshot")
    assert seen["observer"] is None


def test_json_repeated_snapshot_and_null_tail_do_not_double(usage_http, tmp_path, monkeypatch):
    session, seen = asyncio.run(_drive(
        usage_http, tmp_path, monkeypatch, "beta-snapshot", model_params=_JSON_PARAMS,
    ))
    assert usage_http.snapshot() == [{"mode": "beta-snapshot", "stream": True}]
    _assert_snapshot_row(session, "beta-snapshot")
    assert seen.get("error") is None
    assert seen["observer"] is None


def test_json_checkpoint_keeps_the_same_snapshot(usage_http, tmp_path, monkeypatch):
    from tests.test_session_checkpoint import install_saver, native_saver

    async def scenario():
        async with native_saver("sqlite", tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session, seen = await _drive(
                usage_http,
                tmp_path,
                monkeypatch,
                "beta-snapshot",
                persist_session=True,
                model_params=_JSON_PARAMS,
            )
            assert seen.get("error") is None
            assert len(usage_http.snapshot()) == 1
            row = _assert_snapshot_row(session, "beta-snapshot")
            assert len(_rows(session)) == session._llm_call_count == 1
            before = session.checkpoint_usage_snapshot()
            cold = AgentSession.load(session.session_id)
            assert cold.checkpoint_usage_snapshot() == before
            assert cold.get_token_usage_calls()[0]["prompt_tokens"] == row["prompt_tokens"]
            assert seen["observer"] is None
    asyncio.run(scenario())


def test_json_zero_after_positive_does_not_erase(usage_http, tmp_path, monkeypatch):
    session, seen = asyncio.run(_drive(
        usage_http, tmp_path, monkeypatch, "beta-zero-after", model_params=_JSON_PARAMS,
    ))
    assert seen.get("error") is None
    _assert_snapshot_row(session, "beta-zero-after")


def test_json_legal_zero_stays_complete(usage_http, tmp_path, monkeypatch):
    session, _seen = asyncio.run(_drive(
        usage_http, tmp_path, monkeypatch, "beta-zero", model_params=_JSON_PARAMS,
    ))
    assert len(_rows(session)) == 1
    row = _rows(session)[0]
    assert row["usage_status"] == "complete"
    assert row["missing_usage_fields"] == []
    assert (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]) == (0, 0, 0)
    cumulative = session.get_cumulative_token_usage()["local:fake-beta-zero"]
    assert cumulative["call_count"] == 1
    assert (
        cumulative["prompt_tokens"],
        cumulative["completion_tokens"],
        cumulative["total_tokens"],
    ) == (0, 0, 0)


@pytest.mark.parametrize("mode", ["beta-blank", "beta-empty", "beta-partial", "beta-illegal"])
def test_json_missing_or_illegal_usage_stays_incomplete(usage_http, tmp_path, monkeypatch, mode):
    session, _seen = asyncio.run(_drive(
        usage_http, tmp_path, monkeypatch, mode, model_params=_JSON_PARAMS,
    ))
    assert len(usage_http.snapshot()) == 1
    assert len(_rows(session)) == 1
    row = _rows(session)[0]
    assert row["usage_status"] == "incomplete"
    assert row["missing_usage_fields"]
    assert session.get_cumulative_token_usage() == {}


def test_json_tool_call_and_reasoning_stay_intact(usage_http, tmp_path, monkeypatch):
    invoked = []

    @tool
    def lookup_note(name: str) -> str:
        """Read one local note by name."""
        invoked.append(name)
        return f"note:{name}"

    session, seen = asyncio.run(_drive(
        usage_http,
        tmp_path,
        monkeypatch,
        "beta-tools",
        max_rounds=3,
        tools=[lookup_note],
        model_params=_JSON_PARAMS,
    ))
    assert seen.get("error") is None
    assert [item["stream"] for item in usage_http.snapshot()] == [True, True]
    assert invoked == ["demo"]
    rows = _rows(session)
    assert len(rows) == 2
    assert (
        rows[0]["prompt_tokens"],
        rows[0]["completion_tokens"],
        rows[0]["reasoning_tokens"],
    ) == (11, 4, 2)
    assert (rows[1]["prompt_tokens"], rows[1]["completion_tokens"]) == (3, 1)
    assistants = [item for item in session.record if item["type"] == "assistant"]
    assert any(item.get("reasoning_content") == "local-note" for item in assistants)
    tool_rows = [item for item in session.record if item.get("type") == "tool"]
    assert len(tool_rows) == 1
    assert assistants[-1]["content"] == "after-tool"


async def _run_agent_node(server, tmp_path, monkeypatch, *, json_mode):
    _install_manager(tmp_path, monkeypatch, server.base_url)
    monkeypatch.setattr("src.config.SESSION_CHECKPOINT_ENABLED", False)
    agent = AgentDefinition(
        agent_type="default",
        description="local fixture",
        tools=[],
        model=None,
        model_params=dict(_JSON_PARAMS) if json_mode else {},
        system_prompt_template="",
        include_skills=False,
        include_rules=False,
    )
    monkeypatch.setattr("src.agent.definition.get_agent_definition", lambda _name: agent)
    monkeypatch.setattr("src.agent.definition.get_default_agent_definition", lambda: agent)

    async def _no_save(self, *args, **kwargs):
        return None

    monkeypatch.setattr(AgentSession, "async_save", _no_save)
    manager = SessionManager()
    manager._prompt_builder = SimpleNamespace(build=lambda *_args, **_kwargs: "Local fixture.")
    manager._tool_assembler = SimpleNamespace(build=lambda *_args, **_kwargs: [])
    from src.workflow.definition import NodeExecutionState, WorkflowDef, WorkflowNode
    from src.workflow.nodes.agent import AgentNode
    from src.workflow.nodes.base import NodeContext

    node = WorkflowNode(
        id="writer",
        node_type="agent",
        agent_type="default",
        first_message="fixture",
        auto_flow=True,
        enable_complete_node_task=False,
        model_override="local:fake-beta-snapshot",
    )
    definition = WorkflowDef(workflow_id="wf-usage", name="usage", nodes=[node])
    result = await asyncio.wait_for(AgentNode().execute(NodeContext(
        definition=definition,
        node_def=node,
        node_state=NodeExecutionState(node_id="writer"),
        shared_ws=tmp_path,
        workflow_id="wf-usage",
        task_id="task-usage",
        session_manager=manager,
    )), timeout=20)
    try:
        session = manager.sessions[result.session_id]
        return result, session
    finally:
        _persistence_manager.unregister(result.session_id)


@pytest.mark.parametrize("json_mode", [False, True])
def test_agent_node_text_and_json_record_one_snapshot(usage_http, tmp_path, monkeypatch, json_mode):
    result, session = asyncio.run(_run_agent_node(
        usage_http, tmp_path, monkeypatch, json_mode=json_mode,
    ))
    assert result.status == "completed"
    assert result.error == ""
    assert usage_http.snapshot() == [{"mode": "beta-snapshot", "stream": True}]
    _assert_snapshot_row(session, "beta-snapshot")
    totals = result.token_usage["local:fake-beta-snapshot"]
    assert (totals["prompt_tokens"], totals["completion_tokens"], totals["call_count"]) == (11, 4, 1)
