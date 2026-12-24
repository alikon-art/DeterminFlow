"""压缩器沿用节点配置、节点"不启用压缩"开关、截断上限跟随模型窗口。"""
import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import src.config as config
from src.agent import session as session_module
from src.agent.session import AgentSession
from src.agent.session_errors import workflow_agent_failure_info
from src.compression.checker import CompressionDecision, CompressionStrategy
from src.compression.errors import ContextWindowExceededError
from src.compression.strategies.full import FullCompactStrategy
from src.core.graph_builder import _make_llm_node
from src.core.model_manager import ModelManager
from src.session.context import set_session_context
from src.workflow.definition import WorkflowDef, WorkflowNode
from src.workflow.runtime_models import current_node_error_info

FINGERPRINT = "a" * 64


def _sse(*events: dict) -> bytes:
    lines = [f"data: {json.dumps(event)}\n\n" for event in events]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


def _chunk(content: str, finish: str | None = None) -> dict:
    return {
        "id": "c", "object": "chat.completion.chunk", "created": 1, "model": "qwen",
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": finish}],
    }


def test_compressor_streams_with_node_params_fixed_temperature_text_and_budget(
    tmp_path, monkeypatch,
):
    models = tmp_path / "models.json"
    models.write_text(json.dumps({
        "default_params": {
            "temperature": 0.7, "presence_penalty": 1.7,
            "response_format": {"type": "json_object"},
        },
        "retry": {"max_retries": 0, "delays": []},
        "providers": {"relay": {
            "provider_type": "qwen", "api_format": "openai", "name": "relay",
            "base_url": "https://unit.invalid/v1", "api_key": "test-only",
            "models": ["qwen"],
        }},
    }))
    manager = ModelManager(str(models))
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: manager)
    requests: list[httpx.Request] = []

    async def handler(request):
        requests.append(request)
        body = _sse(_chunk("<summary>第一段"), _chunk("，第二段</summary>", "stop"))
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    from src.core import llm_client
    real_create_llm = llm_client.create_llm
    strategy = FullCompactStrategy()
    monkeypatch.setattr(
        strategy, "_prepare_compressor_request",
        lambda *args, **kwargs: [HumanMessage(content="资料")],
    )

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            monkeypatch.setattr(
                "src.core.llm_client.create_llm",
                lambda **kwargs: real_create_llm(**kwargs, http_async_client=http),
            )
            for session_id in ("workflow-original", "workflow-retry"):
                session = AgentSession(
                    session_id=session_id, agent_type="test", runtime_scope="workflow",
                    workflow_id="workflow", task_id="task",
                )
                session.node_id = "node"
                async with session._invocation_scope():
                    summary = await strategy._generate_summary(
                        [HumanMessage(content="资料")],
                        model_override="relay:qwen",
                        max_tokens=777,
                        max_retry_count=0,
                        model_params={
                            "thinking_enabled": True,
                            "thinking_budget": 2048,
                            "temperature": 1.2,
                            "response_format": {"type": "json_object"},
                        },
                        request_fingerprint=FINGERPRINT,
                    )
                assert summary == "第一段，第二段"

    asyncio.run(scenario())

    assert len(requests) == 2
    payload = json.loads(requests[0].content)
    assert payload["stream"] is True
    assert payload["temperature"] == 0.3
    assert "response_format" not in payload
    assert payload["max_completion_tokens"] == 777
    assert payload["enable_thinking"] is True
    assert payload["thinking_budget"] == 2048
    assert all(request.headers["X-DeterminFlow-Request-Fingerprint"] == FINGERPRINT for request in requests)
    sessions = [request.headers["X-DeterminFlow-Session-Fingerprint"] for request in requests]
    assert all(len(item) == 64 for item in sessions)
    assert sessions[0] != sessions[1]


class _RecordingScheduler:
    def __init__(self):
        self.calls: list[dict] = []
        self.config_manager = SimpleNamespace(
            get_reactive_compact_config=lambda: {"maxRetryCount": 0},
        )

    async def execute(self, *, decision, messages, **kwargs):
        self.calls.append({"strategy": decision.strategy, **kwargs})
        return [messages[0], AIMessage(content="<summary>s</summary>")]

    def compact_tool_results_for_request(self, messages, **_kwargs):
        return messages


def _session(monkeypatch, *, disabled: bool) -> tuple[AgentSession, _RecordingScheduler]:
    scheduler = _RecordingScheduler()
    checker = SimpleNamespace(
        pre_check=lambda **_kw: CompressionDecision(CompressionStrategy.FULL, "over"),
        hard_limit_exceeded=lambda **_kw: True,
        get_context_stats=lambda *_a, **_kw: {"max_tokens": 10},
    )
    monkeypatch.setattr(session_module, "get_compression_checker", lambda: checker)
    monkeypatch.setattr(session_module, "get_compression_scheduler", lambda: scheduler)
    session = AgentSession(session_type="sub", agent_type="writer", task_description="t")
    session.model_id = "relay:qwen"
    session.model_params = {"thinking_enabled": True}
    session.request_fingerprint = FINGERPRINT
    session.disable_compression = disabled
    session.lc_messages = [SystemMessage(content="s"), HumanMessage(content="资料" * 50)]

    async def no_io(*_args, **_kwargs):
        return None

    session._insert_compression_marker = no_io
    session.async_save = no_io
    return session, scheduler


def test_full_compact_receives_session_params_and_disabled_session_skips_it(monkeypatch):
    enabled, scheduler = _session(monkeypatch, disabled=False)
    asyncio.run(enabled._check_and_compress_messages())
    assert scheduler.calls[0]["strategy"] == CompressionStrategy.FULL
    assert scheduler.calls[0]["model_params"] == {"thinking_enabled": True}
    assert scheduler.calls[0]["request_fingerprint"] == FINGERPRINT

    disabled, scheduler = _session(monkeypatch, disabled=True)
    original = list(disabled.lc_messages)
    asyncio.run(disabled._check_and_compress_messages())
    assert scheduler.calls == []
    assert disabled.lc_messages == original
    assert asyncio.run(disabled.compress())["success"] is False

    restored = AgentSession.from_dict(disabled.to_dict())
    assert restored.disable_compression is True


def _run_node(model, messages, *, window: int, monkeypatch):
    # 只验证压缩开关；检查点矩阵模式下的原生检查点路径不在本用例范围内。
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    monkeypatch.setattr(
        "src.core.model_manager.get_model_manager",
        lambda: SimpleNamespace(get_model_info=lambda _m=None: {"maxContextTokens": window}),
    )
    node = _make_llm_node(model, [])

    async def scenario():
        set_session_context(session=SimpleNamespace(disable_compression=True))
        return await node({
            "messages": messages, "session_id": "s", "agent_type": "writer",
            "remaining_rounds": 2, "metadata": {"model_id": "relay:qwen"},
        })

    return asyncio.run(scenario())


def test_disabled_session_fails_over_window_without_trimming_or_retry(monkeypatch):
    class Model:
        def __init__(self, error=None):
            self.calls = 0
            self.error = error

        async def ainvoke(self, _messages):
            self.calls += 1
            if self.error:
                raise self.error
            return AIMessage(content="ok")

    oversized = Model()
    with pytest.raises(ContextWindowExceededError) as raised:
        _run_node(
            oversized,
            [SystemMessage(content="s"), HumanMessage(content="资料" * 600)],
            window=500,
            monkeypatch=monkeypatch,
        )
    assert oversized.calls == 0
    assert raised.value.max_context_tokens == 500
    assert raised.value.estimated_tokens > 500

    # 本地估算未超限、上游仍报超长：不丢轮重试，直接失败。
    overflow = Model(RuntimeError("context overflow"))
    with pytest.raises(ContextWindowExceededError):
        _run_node(
            overflow,
            [SystemMessage(content="s"), HumanMessage(content="old"),
             AIMessage(content="old answer"), HumanMessage(content="current")],
            window=100000,
            monkeypatch=monkeypatch,
        )
    assert overflow.calls == 1


def test_context_window_failure_keeps_code_and_numbers_for_workflow_and_session():
    error = ContextWindowExceededError(130000, 128000)
    info = workflow_agent_failure_info(exception=error)
    assert info == {
        "code": "context_window_exceeded",
        "estimated_tokens": 130000,
        "max_context_tokens": 128000,
    }
    assert current_node_error_info("failed", str(error), info) == info

    session = AgentSession(session_type="sub", agent_type="writer", task_description="t")
    message = session._record_terminal_error(error)
    assert session.last_error["code"] == "context_window_exceeded"
    assert "130000" in message and "128000" in message


def test_truncation_limit_follows_model_window(monkeypatch):
    session = AgentSession(session_type="sub", agent_type="writer", task_description="t")
    session.model_id = "relay:qwen"
    monkeypatch.setattr(
        "src.core.model_manager.get_model_manager",
        lambda: SimpleNamespace(get_model_info=lambda _m=None: {"maxContextTokens": 300000}),
    )
    assert session._model_context_window() == 300000

    def unavailable():
        raise RuntimeError("models not loaded")

    monkeypatch.setattr("src.core.model_manager.get_model_manager", unavailable)
    assert session._model_context_window() == config.MAX_CONTEXT_TOKENS


def test_disable_compression_definition_round_trip_and_validation():
    node = WorkflowNode.from_dict({"id": "outline", "disable_compression": True})
    assert node.disable_compression is True
    assert WorkflowNode.from_dict(node.to_dict()).disable_compression is True
    assert WorkflowNode.from_dict({"id": "legacy"}).disable_compression is False

    invalid = WorkflowDef(nodes=[WorkflowNode(id="outline", disable_compression="yes")])
    assert any("不启用压缩" in error for error in invalid.validate())
