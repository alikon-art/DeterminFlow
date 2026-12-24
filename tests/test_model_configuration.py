import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core import model_configuration, model_manager, model_probe
from src.core.llm_client import _merge_params
from src.web.api_routes import router


@pytest.fixture
def manager(tmp_path, monkeypatch):
    path = tmp_path / "models.json"
    families = ["qwen", "deepseek", "glm", "kimi", "minimax", "mimo", "anthropic"]
    path.write_text(
        json.dumps(
            {
                "providers": {
                    "relay": {
                        "provider_type": "openai_compatible",
                        "models": families,
                        "base_url": "https://relay.example/v1",
                        "api_key": "test-secret",
                        "models_config": {
                            family: {"provider_type": family} for family in families
                        },
                        "hyperparameter_values": {"max_completion_tokens": 8192},
                    }
                }
            }
        )
    )
    value = model_manager.ModelManager(str(path))
    monkeypatch.setattr(model_manager, "_model_manager", value)
    return value


def test_validation_normalizes_alias_and_matches_runtime_budget_precedence(manager):
    manager.config["default_params"] = {"thinking_budget": 4096}
    result = model_configuration.validate_model_configuration(
        "relay:qwen", {"reasoning_effort": "high"}
    )
    assert result["provider_type"] == "qwen"
    assert result["model_params"] == {
        "reasoning_effort": "xhigh",
        "thinking_budget": None,
    }
    kwargs = {}
    _merge_params(
        manager,
        "relay",
        "qwen",
        manager.get_provider("relay"),
        result["model_params"],
        kwargs,
    )
    assert kwargs["extra_body"] == {
        "enable_thinking": True,
        "reasoning_effort": "xhigh",
    }
    canonical = model_configuration.validate_model_configuration(
        "relay:qwen", result["model_params"]
    )
    assert canonical == result
    budget = model_configuration.validate_model_configuration(
        "relay:qwen",
        {
            "reasoning_effort": "high",
            "thinking_budget": 4096,
        },
    )
    assert budget["model_params"] == {"thinking_budget": 4096}


# Provider feature allowlists, enum choices, boolean coercion, NaN, overflow,
# numeric range, nullability, integer precision, unsupported output schema and
# both thinking-budget bounds fail before inference.
@pytest.mark.parametrize(
    "family,params,error",
    [
        ("minimax", {"reasoning_effort": "high"}, "Unsupported model parameters"),
        ("glm", {"thinking_enabled": False}, "Unsupported model parameters"),
        ("glm", {"reasoning_effort": "medium"}, "reasoning_effort"),
        ("qwen", {"temperature": True}, "temperature"),
        ("qwen", {"temperature": float("nan")}, "temperature"),
        ("qwen", {"stream_chunk_timeout": 10**500}, "stream_chunk_timeout"),
        ("qwen", {"temperature": 2.1}, "temperature"),
        ("qwen", {"top_p": None}, "cannot be null"),
        ("qwen", {"thinking_budget": 100.5}, "integer"),
        ("qwen", {"response_format": {"type": "json_schema"}}, "response_format"),
        ("anthropic", {"thinking_budget": 512}, "thinking_budget"),
        ("anthropic", {"thinking_budget": 8192}, "less than max_tokens"),
    ],
)
def test_invalid_params_fail_before_any_inference(manager, family, params, error):
    with pytest.raises(ValueError, match=error):
        model_configuration.validate_model_configuration("relay:" + family, params)


def test_default_false_zero_and_null_semantics_survive_validation(manager):
    result = model_configuration.validate_model_configuration(
        "relay:qwen",
        {
            "reasoning_effort": None,
            "thinking_enabled": False,
            "temperature": 0,
            "response_format": None,
            "thinking_budget": None,
        },
    )
    assert result["model_params"] == {
        "thinking_enabled": False,
        "temperature": 0,
        "response_format": None,
        "thinking_budget": None,
    }
    assert model_configuration.validate_model_configuration(
        "relay:qwen", {"top_p": 1}
    ) == (
        model_configuration.validate_model_configuration("relay:qwen", {"top_p": 1.0})
    )


def test_fingerprint_tracks_params_family_and_effective_defaults(manager):
    validate = model_configuration.validate_model_configuration
    initial = validate("relay:glm", {})["fingerprint"]
    assert validate("relay:glm", {"reasoning_effort": "low"})["fingerprint"] != initial
    manager.config["default_params"] = {"temperature": 0.3}
    changed = validate("relay:glm", {})["fingerprint"]
    assert changed != initial
    manager.config["providers"]["relay"]["models_config"]["glm"]["provider_type"] = (
        "kimi"
    )
    assert validate("relay:glm", {})["fingerprint"] != changed


def test_validation_api_needs_no_credentials_and_rejects_unknown_models(
    manager, monkeypatch
):
    manager.config["providers"]["relay"]["api_key"] = ""
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        result = client.post(
            "/api/model-providers/models/validate",
            json={
                "model": "relay:deepseek",
                "model_params": {"reasoning_effort": "ultra"},
            },
        )
        assert result.status_code == 200
        assert result.json()["model_params"] == {"reasoning_effort": "max"}
        assert "base_url" not in result.text and "api_key" not in result.text
        for body in [
            {"model": "relay:missing"},
            {"model": "relay:glm", "api_key": "secret"},
        ]:
            assert (
                client.post(
                    "/api/model-providers/models/validate", json=body
                ).status_code
                == 422
            )


def test_parameter_probe_keeps_current_controls_and_configured_output_limit(
    manager, monkeypatch
):
    captured = {}

    async def invoke(prompt):
        assert "JSON" in prompt
        return SimpleNamespace(content='{"ok":true}')

    def create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(ainvoke=invoke)

    monkeypatch.setattr(model_probe, "create_llm", create)
    params = {
        "reasoning_effort": "high",
        "thinking_enabled": True,
        "response_format": {"type": "json_object"},
    }
    result = asyncio.run(
        model_probe.probe_configured_model("relay:qwen", model_params=params)
    )
    assert result["ok"] is True
    assert captured["model_params"] == result["model_params"]
    assert captured["model_params"]["reasoning_effort"] == "xhigh"
    assert captured["provider_retries_enabled"] is False
    assert "max_tokens" not in captured
    assert (
        result["fingerprint"]
        == model_configuration.validate_model_configuration("relay:qwen", params)[
            "fingerprint"
        ]
    )


def test_probe_rejects_configuration_drift_during_inference(manager, monkeypatch):
    async def invoke(prompt):
        manager.config["default_params"] = {"temperature": 0.2}
        return SimpleNamespace(content="OK")

    monkeypatch.setattr(
        model_probe, "create_llm", lambda **kwargs: SimpleNamespace(ainvoke=invoke)
    )
    with pytest.raises(model_probe.ModelProbeError, match="检测期间"):
        asyncio.run(model_probe.probe_configured_model("relay:glm", model_params={}))
