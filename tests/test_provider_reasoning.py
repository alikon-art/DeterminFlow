"""Family declarations must match the parameters sent to the upstream API."""

import json

import httpx
import pytest

from src.core.llm_client import create_llm
from src.core.model_manager import ModelManager

from src.core.provider_adapters import (
    build_provider_request,
    get_model_param_schema,
    get_provider_adapter,
    get_reasoning_control,
)


@pytest.mark.parametrize("family,efforts", [
    ("deepseek", ["low", "high", "max"]),
    ("qwen", ["low", "medium", "xhigh"]),
    ("glm", ["low", "high", "max"]),
    ("kimi", ["low", "high", "max"]),
])
def test_declared_efforts_are_sent_as_top_level_chat_fields(family, efforts):
    schema = get_model_param_schema(family)
    assert schema["reasoning_effort"]["options"] == efforts
    assert "option_labels" not in schema["reasoning_effort"]
    assert get_reasoning_control(family)["field"] == "reasoning_effort"
    assert get_provider_adapter(family)["model_params"] == schema
    for effort in efforts:
        request = build_provider_request(family, {"reasoning_effort": effort}, {})
        assert request["extra_body"]["reasoning_effort"] == effort
        assert "reasoning_effort" not in request["client_kwargs"]


# Each spelling is accepted by the corresponding provider alias map while the
# public choices stay unchanged.
@pytest.mark.parametrize("family,alias,canonical", [
    ("deepseek", "minimal", "low"),
    ("deepseek", "medium", "high"),
    ("deepseek", "xhigh", "high"),
    ("deepseek", "ultra", "max"),
    ("qwen", "minimal", "low"),
    ("qwen", "high", "xhigh"),
    ("qwen", "max", "xhigh"),
])
def test_legacy_aliases_are_normalized_without_adding_menu_options(family, alias, canonical):
    request = build_provider_request(family, {"reasoning_effort": alias}, {})
    assert request["extra_body"]["reasoning_effort"] == canonical
    assert alias not in get_model_param_schema(family)["reasoning_effort"]["options"]


# Each provider rejects a value outside its own allowlist. Boolean and list
# inputs also check non-string rejection.
@pytest.mark.parametrize("family,effort", [
    ("glm", "medium"), ("kimi", "xhigh"), ("deepseek", "none"),
    ("qwen", "ultra"), ("openai", "max"), ("anthropic", "invalid"),
    ("glm", True), ("kimi", ["high"]),
])
def test_unsupported_efforts_fail_before_an_upstream_call(family, effort):
    with pytest.raises(ValueError, match="reasoning_effort"):
        build_provider_request(family, {"reasoning_effort": effort}, {})


@pytest.mark.parametrize("family,on_type", [("mimo", "enabled"), ("minimax", "adaptive")])
@pytest.mark.parametrize("enabled", [True, False])
def test_toggle_only_families_never_send_effort_or_budget(family, on_type, enabled):
    assert get_reasoning_control(family) is None
    assert "reasoning_effort" not in get_model_param_schema(family)
    request = build_provider_request(family, {
        "thinking_enabled": enabled,
        "reasoning_effort": "high",
        "thinking_budget": 4096,
    }, {})
    assert request["extra_body"] == {
        "thinking": {"type": on_type if enabled else "disabled"},
    }


@pytest.mark.parametrize("family,body", [
    ("deepseek", {"thinking": {"type": "disabled"}}),
    ("qwen", {"enable_thinking": False}),
])
def test_disabled_thinking_omits_effort(family, body):
    request = build_provider_request(family, {
        "thinking_enabled": False, "reasoning_effort": "high",
    }, {})
    assert request["extra_body"] == body


@pytest.mark.parametrize("family", ["glm", "kimi"])
def test_effort_only_families_do_not_forward_stale_thinking_toggles(family):
    request = build_provider_request(family, {
        "thinking_enabled": False, "thinking_budget": 4096, "reasoning_effort": "low",
    }, {})
    assert "thinking_enabled" not in get_model_param_schema(family)
    assert request["extra_body"] == {"reasoning_effort": "low"}


def test_qwen_legacy_budget_configuration_sends_only_budget():
    request = build_provider_request("qwen", {
        "thinking_enabled": True, "thinking_budget": 4096, "reasoning_effort": "high",
    }, {})
    assert request["extra_body"] == {"enable_thinking": True, "thinking_budget": 4096}


def test_openai_and_anthropic_retain_native_protocol_mappings():
    request = build_provider_request("openai", {}, {})
    assert request["client_kwargs"]["reasoning_effort"] == "medium"
    assert get_reasoning_control("openai")["field"] == "reasoning.effort"
    request = build_provider_request("anthropic", {"reasoning_effort": "max"}, {})
    assert request["client_kwargs"]["output_config"] == {"effort": "max"}
    assert get_reasoning_control("anthropic")["field"] == "output_config.effort"


@pytest.mark.parametrize("family,effort,expected", [
    ("deepseek", "ultra", {"thinking": {"type": "enabled"}, "reasoning_effort": "max"}),
    ("qwen", "high", {"enable_thinking": True, "reasoning_effort": "xhigh"}),
    ("glm", "low", {"reasoning_effort": "low"}),
    ("kimi", "max", {"reasoning_effort": "max"}),
    ("mimo", "high", {"thinking": {"type": "enabled"}}),
    ("minimax", "high", {"thinking": {"type": "adaptive"}}),
])
def test_family_override_reaches_serialized_sdk_request(tmp_path, monkeypatch, family, effort, expected):
    config = tmp_path / "models.json"
    config.write_text(json.dumps({"providers": {"relay": {
        "name": "Shared relay", "provider_type": "openai_compatible",
        "base_url": "https://relay.example.test/v1", "api_key": "test-key",
        "models": ["chosen-model"],
        "models_config": {"chosen-model": {"provider_type": family}},
    }}}))
    manager = ModelManager(str(config))
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: manager)
    requests = []

    def upstream(request):
        requests.append(request)
        return httpx.Response(200, json={
            "id": "completion-test", "object": "chat.completion", "created": 1,
            "model": "chosen-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        })

    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        llm = create_llm(
            model_override="relay:chosen-model", model_params={"reasoning_effort": effort},
            streaming=False, provider_retries_enabled=False, http_client=client,
        )
        assert llm.invoke("test").content == "ok"
    assert len(requests) == 1
    assert str(requests[0].url) == "https://relay.example.test/v1/chat/completions"
    body = json.loads(requests[0].content)
    assert body["model"] == "chosen-model"
    assert {key: body[key] for key in ["thinking", "enable_thinking", "reasoning_effort", "thinking_budget"] if key in body} == expected
    assert "extra_body" not in body
