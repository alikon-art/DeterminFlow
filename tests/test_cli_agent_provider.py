"""阶段 A：`cli_agent` Provider 类型、默认模型与原生客户端的 fail-closed。"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from src.core.model_manager import ModelManager
from src.core.provider_adapters import (
    build_provider_request,
    get_api_format,
    get_model_param_schema,
    normalize_provider_type,
)

from tests.session_runtime_fixture import fixture_registry


def test_cli_agent_adapter_is_declared():
    assert normalize_provider_type("cli_agent") == "cli_agent"
    assert get_api_format("cli_agent") == "cli_agent"
    assert get_model_param_schema("cli_agent")["reasoning_effort"]["options"] == ["low", "medium", "high", "xhigh", "max"]
    assert build_provider_request("cli_agent", {"reasoning_effort": "xhigh"}, {}) == {"client_kwargs": {}, "extra_body": {}}
    with pytest.raises(ValueError):
        build_provider_request("cli_agent", {"reasoning_effort": "ultra"}, {})


@pytest.fixture
def model_manager(tmp_path):
    config_path = tmp_path / "models_config.json"
    config_path.write_text(json.dumps({
        "providers": {
            "claude_code": {"name": "Claude Code", "provider_type": "cli_agent", "cli": "claude",
                            "models": ["claude-opus-5-5"]},
            "native": {"name": "Native", "provider_type": "openai_compatible", "api_key": "k",
                       "base_url": "http://127.0.0.1:1/v1", "models": ["m1"]},
        },
        "default_params": {},
    }), encoding="utf-8")
    return ModelManager(str(config_path))


def test_default_model_skips_cli_providers(model_manager, monkeypatch):
    monkeypatch.setattr("src.core.model_manager.get_determinflow_env", lambda *_a, **_k: str(Path("/nonexistent")))
    assert model_manager.get_all_models() == ["claude_code:claude-opus-5-5", "native:m1"]
    assert model_manager.get_native_models() == ["native:m1"]
    assert model_manager.get_default_model() == "native:m1"
    assert model_manager.get_provider_schema("cli_agent")["display_name"] == "CLI Agent（本机订阅）"
    assert model_manager.get_model_capabilities("claude_code:claude-opus-5-5")["provider_type"] == "cli_agent"
    model_manager.update_provider("claude_code", {"cli_path": "/opt/claude", "api_key": "ignored"})
    assert model_manager.get_provider("claude_code")["cli_path"] == "/opt/claude"
    model_manager.add_provider("grok_build", {"name": "Grok", "provider_type": "cli_agent", "cli": "grok", "models": ["x"]})
    assert model_manager.get_provider_type("grok_build") == "cli_agent"


def test_native_llm_client_rejects_cli_models(model_manager, monkeypatch):
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: model_manager)
    from src.core.llm_client import ModelConfigurationNotAvailableError, create_llm, create_startup_llm

    with pytest.raises(ModelConfigurationNotAvailableError, match="CLI 委托运行时"):
        create_llm(model_override="claude_code:claude-opus-5-5")
    deferred = create_startup_llm(model_override="claude_code:claude-opus-5-5")
    assert type(deferred).__name__ == "DeferredChatModel"


def test_probe_routes_cli_models_to_registered_probe(model_manager, monkeypatch, tmp_path):
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: model_manager)
    monkeypatch.setattr("src.config.CLI_AGENT_SESSIONS_ENABLED", True)
    binary = tmp_path / "fixture-cli"
    binary.touch(mode=0o700)
    model_manager.add_provider("fixture", {
        "name": "Fixture CLI", "provider_type": "cli_agent", "cli": "fixture",
        "cli_path": str(binary), "models": ["test-model"],
    })
    from src.core.model_probe import ModelProbeError, probe_configured_model

    async def probe(provider, model):
        assert provider == {"cli": "fixture", "cli_path": str(binary), "provider_id": "fixture"}
        assert model == "test-model"
        return {"ok": True, "usage_accounting": "subscription", "cli_path": provider["cli_path"]}

    registry = fixture_registry(probe=probe)
    result = asyncio.run(probe_configured_model("fixture:test-model", runtime_registry=registry))
    assert result == {"ok": True, "usage_accounting": "subscription", "cli_path": str(binary)}
    model_manager.update_provider("fixture", {"cli_path": str(tmp_path / "missing")})
    with pytest.raises(ModelProbeError) as excinfo:
        asyncio.run(probe_configured_model("fixture:test-model", runtime_registry=registry))
    assert excinfo.value.code == "cli_unavailable"


@pytest.mark.parametrize("mode", [None, 0o600, 0o700], ids=["missing", "non-executable", "executable"])
def test_resolve_explicit_cli_path(tmp_path, monkeypatch, mode):
    from src.cli_agent.launch import CliRuntimeUnavailable, resolve_cli_path

    monkeypatch.setenv("HOME", str(tmp_path))
    binary = tmp_path / "custom-name"
    if mode is not None:
        binary.touch(mode=mode)
    provider = {"cli": "fixture", "cli_path": "~/custom-name"}
    if mode == 0o700:
        assert resolve_cli_path(provider) == str(binary)
    else:
        with pytest.raises(CliRuntimeUnavailable):
            resolve_cli_path(provider)


def test_resolve_explicit_path_rejects_relative_paths_and_directories(tmp_path, monkeypatch):
    from src.cli_agent.launch import CliRuntimeUnavailable, resolve_cli_path

    monkeypatch.chdir(tmp_path)
    (tmp_path / "binary").touch(mode=0o700)
    for path in ("binary", str(tmp_path)):
        with pytest.raises(CliRuntimeUnavailable):
            resolve_cli_path({"cli_path": path})


def test_resolve_cli_path_tries_path_then_fallback_directories_per_candidate(tmp_path, monkeypatch):
    from src.cli_agent import launch

    monkeypatch.setenv("HOME", str(tmp_path))
    directories = [tmp_path / name for name in ("path", ".local/bin", "homebrew/bin", "local/bin")]
    monkeypatch.setenv("PATH", str(directories[0]))
    monkeypatch.setattr(launch, "_CLI_SEARCH_DIRS", ("~/.local/bin", *map(str, directories[2:])))
    binaries = [directory / "first-cli" for directory in directories]
    for binary in binaries:
        binary.parent.mkdir(parents=True)
        binary.touch(mode=0o700)
    alternate = directories[0] / "second-cli"
    alternate.touch(mode=0o700)

    for expected in [*binaries, alternate]:
        assert launch.resolve_cli_path({"cli": "fixture"}, ("first-cli", "second-cli")) == str(expected)
        expected.unlink()
    with pytest.raises(launch.CliRuntimeUnavailable, match="fixture"):
        launch.resolve_cli_path({"cli": "fixture"}, ("first-cli", "second-cli"))


def test_resolve_cli_path_uses_old_plugins_cli_name(tmp_path, monkeypatch):
    from src.cli_agent.launch import resolve_cli_path

    monkeypatch.setenv("PATH", str(tmp_path))
    binary = tmp_path / "fixture"
    binary.touch(mode=0o700)
    assert resolve_cli_path({"cli": "fixture"}) == str(binary)
