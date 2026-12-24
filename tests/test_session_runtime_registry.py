"""验证委托运行时登记及 DF 功能推导。"""
from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.cli_agent.capabilities import CAPABILITY_FLAGS, describe_runtime
from src.extension_api import (
    APPROVAL_REQUESTS,
    PROMPT_APPEND,
    SESSION_RESUME,
    SESSION_RUNTIME_CAPABILITIES,
    SUBAGENTS_DISABLE,
    TERMINAL_TAKEOVER,
    TOOLS_INJECT,
    TURN_INTERRUPT,
    DelegatedSessionRuntime,
    SessionRuntimeDeclaration,
)
from src.extension_host import ExtensionManager
from src.session_runtime.availability import resolve_cli_target
from src.session_runtime.errors import RuntimeUnavailableError
from src.session_runtime.registry import SessionRuntimeRegistry
from src.web.api_routes import router
from tests.session_runtime_fixture import fixture_declaration


class NeverStarted:
    def __init__(self, _host, _startup):
        raise AssertionError("登记不应构造适配器")

    async def run_turn(self, _content):
        raise AssertionError("登记不应执行一轮")

    async def close(self):
        pass

    async def interrupt(self):
        pass


async def probe(_provider, _model):
    raise AssertionError("登记不应探测")


def takeover(external_id, worktree, _provider):
    return {"cmd": external_id, "cwd": worktree}


def declaration(*, capabilities=frozenset(), execution=None):
    return SessionRuntimeDeclaration(
        kind="cli_fixture", cli="fixture", label="Fixture", usage_accounting="subscription",
        capabilities=capabilities, execution=execution or DelegatedSessionRuntime(NeverStarted, probe, takeover),
    )


def test_registration_ignores_unknown_keys_and_uses_live_plugin_state(caplog):
    running = set()
    registry = SessionRuntimeRegistry(owner_is_running=running.__contains__)
    runtime = declaration(capabilities=frozenset({TURN_INTERRUPT, "future.unrecognized"}))
    registry.register_plugin("runtime-owner", [runtime])

    app = FastAPI()
    app.include_router(router)
    app.state.extension_manager = SimpleNamespace(session_runtime_registry=registry)
    client = TestClient(app)

    def listed():
        return {item["kind"]: item for item in client.get("/api/runtimes").json()["runtimes"]}

    before = listed()
    assert set(before) == {"native", "cli_fixture"}
    assert before["native"]["provider"] == "core" and before["native"]["available"]
    entry = before["cli_fixture"]
    assert entry["provider"] == "runtime-owner"
    assert entry["declared_capabilities"] == [TURN_INTERRUPT]
    assert not entry["available"] and "runtime-owner" in entry["unavailable_reason"]
    assert "future.unrecognized" in caplog.text
    running.add("runtime-owner")
    assert listed()["cli_fixture"]["available"]
    running.clear()
    assert not listed()["cli_fixture"]["available"]


def test_duplicate_kind_and_cli_are_rejected():
    registry = SessionRuntimeRegistry()
    runtime = declaration()
    registry.register_plugin("first", [runtime])
    with pytest.raises(ValueError, match="运行时类型重复"):
        registry.register_plugin("second", [runtime])
    with pytest.raises(ValueError, match="运行时 cli 重复"):
        registry.register_plugin("second", [replace(runtime, kind="cli_other")])
    assert registry.get("cli_fixture").plugin_id == "first"
    assert registry.get("cli_other") is None


@pytest.mark.parametrize("missing", ["create", "run_turn", "close", "probe", "interrupt", "takeover"])
def test_missing_declared_interface_is_rejected(missing):
    execution = DelegatedSessionRuntime(NeverStarted, probe, takeover)
    if missing in {"run_turn", "close", "interrupt"}:
        incomplete = type("IncompleteRuntime", (NeverStarted,), {missing: None})
        execution = replace(execution, create=incomplete)
    else:
        execution = replace(execution, **{missing: None})
    registry = SessionRuntimeRegistry()
    with pytest.raises(ValueError, match=f"缺少 {missing} 接口"):
        registry.register_plugin("fixture", [
            declaration(capabilities=frozenset({TURN_INTERRUPT, TERMINAL_TAKEOVER}), execution=execution),
        ])
    assert registry.get("cli_fixture") is None


@pytest.mark.parametrize("strict", [False, True])
def test_invalid_plugin_registration_uses_extension_failure_policy(tmp_path, monkeypatch, strict):
    directory = tmp_path / "extensions" / "conflict"
    directory.mkdir(parents=True)
    (directory / "extension.toml").write_text(
        '[extension]\nid = "conflict"\nname = "Conflict"\nversion = "1.0.0"\napi_version = "1"\n'
        'backend = "fixture:factory"\n',
        encoding="utf-8",
    )
    configured = tmp_path / "config" / "extensions.json"
    configured.parent.mkdir()
    configured.write_text(json.dumps({"enabled": ["conflict"], "strict_startup": strict}), encoding="utf-8")

    def register(registrar):
        registrar.add_session_runtime(declaration())
        registrar.add_session_runtime(declaration())

    monkeypatch.setattr(ExtensionManager, "_load_backend", staticmethod(lambda _spec: SimpleNamespace(register=register)))
    if strict:
        with pytest.raises(ValueError, match="运行时类型重复: cli_fixture"):
            ExtensionManager(tmp_path, discover_entry_points=False)
        return
    manager = ExtensionManager(tmp_path, discover_entry_points=False)
    state = manager.get_state("conflict")
    assert state["status"] == "degraded" and "扩展注册失败" in state["error"]
    assert manager.session_runtime_registry.get("cli_fixture") is None
    assert manager.session_runtime_registry.kinds() == ("native",)


def test_feature_projection_uses_declaration_core_implementation_and_qualification():
    registry = SessionRuntimeRegistry(owner_is_running=lambda _: True)
    minimal = fixture_declaration(
        capabilities={APPROVAL_REQUESTS, TERMINAL_TAKEOVER, TURN_INTERRUPT}, takeover=takeover,
    )
    registry.register_plugin("fixture", [
        declaration(capabilities=SESSION_RUNTIME_CAPABILITIES),
        replace(minimal, kind="cli_minimal", cli="minimal"),
    ])
    native = describe_runtime("native", registry=registry)
    minimal_info = describe_runtime("cli_minimal", registry=registry)
    assert all(native["capabilities"][feature] for feature in CAPABILITY_FLAGS)
    assert all(not minimal_info["capabilities"][feature] for feature in CAPABILITY_FLAGS)
    for feature in CAPABILITY_FLAGS:
        assert minimal_info["unsupported_reasons"][feature]
    assert set(native["declared_capabilities"]) == SESSION_RUNTIME_CAPABILITIES - {TERMINAL_TAKEOVER}
    assert len(minimal_info["declared_capabilities"]) == 7
    assert "未声明" in native["unsupported_reasons"]["terminal_takeover"]
    assert "未声明" in minimal_info["unsupported_reasons"]["history_authority"]

    plugin = describe_runtime("cli_fixture", registry=registry)
    assert {key for key, supported in plugin["capabilities"].items() if supported} == {
        "interrupt", "tool_injection", "terminal_takeover", "approval_requests",
    }
    assert not plugin["capabilities"]["branching"]
    assert plugin["unsupported_reasons"]["branching"]
    assert "尚未" in plugin["unsupported_reasons"]["history_authority"]
    assert "本机" in plugin["unsupported_reasons"]["production"]
    assert set(plugin["unsupported_reasons"]) == {
        key for key, supported in plugin["capabilities"].items() if not supported
    }

    gated = describe_runtime("cli_fixture", registry=registry, ineligible_reason="Cron 自动化不允许")
    assert gated["available"] and not any(gated["capabilities"].values())
    assert gated["unsupported_reasons"]["interrupt"] == "Cron 自动化不允许"
    unavailable = describe_runtime("cli_fixture", registry=registry, unavailable_reason="工作目录不可用")
    assert not unavailable["available"] and set(unavailable["unsupported_reasons"].values()) == {"工作目录不可用"}
    missing = describe_runtime("cli_missing", registry=registry)
    assert missing["label"] == missing["kind"] == "cli_missing" and not missing["available"]
    assert not any(missing["capabilities"].values())
    assert "未登记" in missing["unsupported_reasons"]["interrupt"]


def _executable(tmp_path):
    binary = tmp_path / "cli"
    binary.write_bytes(b"#!/bin/sh\n")
    binary.chmod(0o755)
    return binary


def _provider_registry(monkeypatch, binary, cli_name, capabilities):
    provider = {
        "provider_type": "cli_agent", "cli": cli_name, "cli_path": str(binary), "models": ["model"],
    }
    monkeypatch.setattr(
        "src.core.model_manager.get_model_manager",
        lambda: SimpleNamespace(get_provider=lambda _provider_id: provider),
    )
    registry = SessionRuntimeRegistry(owner_is_running=lambda _owner: True)
    registry.register_plugin("plugin", [replace(
        declaration(capabilities=frozenset(capabilities)),
        kind=f"cli_{cli_name}", cli=cli_name, label=cli_name,
    )])
    return registry


def test_cli_cursor_without_subagents_disable_passes_admission(tmp_path, monkeypatch):
    registry = _provider_registry(
        monkeypatch, _executable(tmp_path), "cursor",
        {PROMPT_APPEND, TOOLS_INJECT, SESSION_RESUME},
    )
    entry, provider, model_name = resolve_cli_target("cursor:model", "cli_cursor", registry)
    assert entry.declaration.kind == "cli_cursor"
    assert SUBAGENTS_DISABLE not in entry.declaration.capabilities
    assert provider["cli"] == "cursor" and provider["provider_id"] == "cursor" and model_name == "model"


def test_other_runtime_without_subagents_disable_is_rejected(tmp_path, monkeypatch):
    registry = _provider_registry(
        monkeypatch, _executable(tmp_path), "fixture",
        {PROMPT_APPEND, TOOLS_INJECT, SESSION_RESUME},
    )
    with pytest.raises(RuntimeUnavailableError, match="subagents.disable"):
        resolve_cli_target("fixture:model", "cli_fixture", registry)


def test_cli_cursor_without_session_resume_is_rejected(tmp_path, monkeypatch):
    registry = _provider_registry(
        monkeypatch, _executable(tmp_path), "cursor",
        {PROMPT_APPEND, TOOLS_INJECT, SUBAGENTS_DISABLE},
    )
    with pytest.raises(RuntimeUnavailableError, match="session.resume"):
        resolve_cli_target("cursor:model", "cli_cursor", registry)
