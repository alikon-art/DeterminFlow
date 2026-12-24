"""CLI 供应商设置与检测的 HTTP 契约，插件和程序均为测试替身。"""
import json
from dataclasses import fields, make_dataclass, replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.model_manager import ModelManager
from src.session_runtime.registry import SessionRuntimeRegistry
from src.web.api_routes import router
from tests.session_runtime_fixture import fixture_declaration


PROVIDERS = "/api/model-providers"
STATUS = f"{PROVIDERS}/saved/cli-status"


def expected_status(status, **values):
    return {
        "status": status,
        "version": None,
        "cli_path": None,
        "login_command": None,
        "reason": None,
        "models": None,
        "models_error": None,
        **values,
    }


@pytest.fixture
def settings(tmp_path, monkeypatch):
    path = tmp_path / "models.json"
    binary = tmp_path / "stored-cli"
    binary.touch(mode=0o700)
    path.write_text(json.dumps({"providers": {
        "saved": {
            "name": "CLI", "provider_type": "cli_agent", "cli": "fixture", "cli_path": str(binary),
        },
        "native-provider": {"name": "Native", "provider_type": "openai"},
    }}), encoding="utf-8")
    manager = ModelManager(str(path))
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: manager)
    monkeypatch.setattr("src.config.CLI_AGENT_SESSIONS_ENABLED", True)
    monkeypatch.setenv("DETERMINFLOW_RUNTIME_ROLE", "controller")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr("src.cli_agent.launch._CLI_SEARCH_DIRS", ("~/.local/bin",))
    inspector = AsyncMock(return_value={"status": "ready", "version": "1.0"})
    probe = AsyncMock(side_effect=AssertionError("新插件应使用 inspect"))
    declaration = fixture_declaration(probe=probe)
    declaration = replace(
        declaration, execution=replace(declaration.execution, inspect=inspector),
        executables=("detected-cli",), model_discovery=True,
    )
    running = {"fixture"}
    registry = SessionRuntimeRegistry(owner_is_running=running.__contains__)
    registry.register_plugin("fixture", [declaration])
    app = FastAPI()
    app.include_router(router)
    extensions = SimpleNamespace(session_runtime_registry=registry)
    app.state.extension_manager = extensions
    return SimpleNamespace(
        client=TestClient(app), path=path, binary=binary, registry=registry, running=running,
        inspector=inspector, probe=probe, extensions=extensions, declaration=declaration,
    )


def read_provider(settings, provider_id):
    return json.loads(settings.path.read_text(encoding="utf-8"))["providers"][provider_id]


def add_provider(settings, **fields):
    return settings.client.post(PROVIDERS, json={
        "provider_id": "new", "name": "New", "provider_type": "cli_agent", "cli": "fixture", **fields,
    })


def test_runtime_list_advertises_cli_and_model_discovery_when_plugin_stops(settings):
    def listed():
        response = settings.client.get("/api/runtimes")
        assert response.status_code == 200
        return {runtime["kind"]: runtime for runtime in response.json()["runtimes"]}

    runtimes = listed()
    assert (runtimes["native"]["cli"], runtimes["native"]["model_discovery"]) == (None, False)
    assert (runtimes["cli_fixture"]["cli"], runtimes["cli_fixture"]["model_discovery"]) == ("fixture", True)
    assert runtimes["cli_fixture"]["available"] is True
    settings.registry.revoke_plugin("fixture")
    stopped = listed()["cli_fixture"]
    assert (stopped["cli"], stopped["model_discovery"], stopped["available"]) == ("fixture", True, False)


@pytest.mark.parametrize("cli", [None, "  ", "unknown"])
def test_add_rejects_missing_and_unregistered_cli(settings, cli):
    assert add_provider(settings, cli=cli).status_code == 400


def test_add_rejects_stopped_cli(settings):
    settings.registry.revoke_plugin("fixture")
    assert add_provider(settings).status_code == 400


def test_add_saves_expanded_path_without_checking_the_file(settings):
    assert add_provider(settings, cli_path="  ~/not-yet-installed  ").status_code == 200
    assert read_provider(settings, "new")["cli_path"] == str(settings.binary.with_name("not-yet-installed"))


def test_add_blank_cli_path_keeps_auto_discovery(settings):
    assert add_provider(settings, cli_path="  ").status_code == 200
    assert "cli_path" not in read_provider(settings, "new")


@pytest.mark.parametrize("payload", [
    {"cli_path": "./relative"},
    {"provider_type": "openai", "cli_path": "/custom", "base_url": "https://example.invalid"},
], ids=["relative", "native"])
def test_add_rejects_invalid_cli_path(settings, payload):
    assert add_provider(settings, **payload).status_code == 400


def test_add_rejects_case_insensitive_id_collision(settings):
    response = add_provider(settings, provider_id="SAVED")
    assert response.status_code == 400
    assert response.json() == {"detail": "Provider SAVED already exists"}


@pytest.mark.parametrize("runtime_state", ["revoked", "unregistered"])
def test_update_persists_path_changes_when_cli_is_unavailable(settings, runtime_state):
    if runtime_state == "revoked":
        settings.registry.revoke_plugin("fixture")
    else:
        settings.extensions.session_runtime_registry = SessionRuntimeRegistry()
    url = f"{PROVIDERS}/saved"
    updated_path = str(settings.binary.with_name("new-cli"))
    assert settings.client.put(url, json={"cli_path": " ~/new-cli "}).status_code == 200
    assert read_provider(settings, "saved")["cli_path"] == updated_path
    assert settings.client.put(url, json={"name": "Renamed"}).status_code == 200
    assert read_provider(settings, "saved")["cli_path"] == updated_path
    assert settings.client.put(url, json={"cli_path": ""}).status_code == 200
    assert "cli_path" not in read_provider(settings, "saved")


@pytest.mark.parametrize("payload", [{"cli": ""}, {"cli": None}, {"cli_path": "relative"}])
def test_update_rejects_clearing_cli_or_writing_relative_path(settings, payload):
    assert settings.client.put(f"{PROVIDERS}/saved", json=payload).status_code == 400
    provider = read_provider(settings, "saved")
    assert (provider["cli"], provider["cli_path"]) == ("fixture", str(settings.binary))


def test_update_rejects_path_for_native_provider(settings):
    assert settings.client.put(f"{PROVIDERS}/native-provider", json={"cli_path": "/custom"}).status_code == 400


@pytest.mark.parametrize(("provider_id", "code"), [("absent", 404), ("native-provider", 400)])
def test_status_checks_provider_before_environment(settings, monkeypatch, provider_id, code):
    monkeypatch.setattr("src.config.CLI_AGENT_SESSIONS_ENABLED", False)
    response = settings.client.post(f"{PROVIDERS}/{provider_id}/cli-status", json={"cli_path": "relative"})
    assert response.status_code == code
    settings.inspector.assert_not_called()


def test_status_checks_environment_before_draft_path(settings, monkeypatch):
    monkeypatch.setenv("DETERMINFLOW_RUNTIME_ROLE", "workflow-executor")
    response = settings.client.post(STATUS, json={"cli_path": "relative"})
    assert response.status_code == 422
    assert response.json()["detail"] == {
        "code": "cli_runtime_not_eligible",
        "message": "只有本机 Controller 进程可以拉起 CLI 委托运行时",
    }
    settings.inspector.assert_not_called()
    settings.probe.assert_not_called()


def test_status_rejects_invalid_draft_before_runtime_lookup(settings):
    settings.registry.revoke_plugin("fixture")
    response = settings.client.post(STATUS, json={"cli_path": " relative "})
    assert response.status_code == 422
    assert response.json()["detail"] == {"code": "invalid_cli_path", "message": "CLI 路径必须是绝对路径"}
    settings.inspector.assert_not_called()


@pytest.mark.parametrize("state", ["unregistered", "revoked", "not-running"])
def test_status_does_not_resolve_paths_or_call_plugin_when_unavailable(settings, monkeypatch, state):
    registry = settings.registry
    if state == "unregistered":
        registry = SessionRuntimeRegistry()
        settings.extensions.session_runtime_registry = registry
    elif state == "revoked":
        registry.revoke_plugin("fixture")
    else:
        settings.running.clear()
    resolver = Mock(side_effect=AssertionError("运行时不可用时不能解析路径"))
    monkeypatch.setattr("src.cli_agent.provider_status.resolve_cli_provider", resolver)

    response = settings.client.post(STATUS, json={"include_models": True})

    assert response.status_code == 200
    assert response.json() == expected_status("error", reason=registry.unavailable_reason("cli_fixture"))
    resolver.assert_not_called()
    settings.inspector.assert_not_called()
    settings.probe.assert_not_called()


@pytest.mark.parametrize("mode", [None, 0o600], ids=["absent", "non-executable"])
def test_status_reports_missing_binary(settings, mode):
    if mode is None:
        settings.binary.unlink()
    else:
        settings.binary.chmod(mode)
    response = settings.client.post(STATUS)
    assert response.status_code == 200
    result = response.json()
    assert result["reason"]
    assert result == expected_status("missing", reason=result["reason"])
    settings.inspector.assert_not_called()
    settings.probe.assert_not_called()


@pytest.mark.parametrize(("body", "selected"), [
    ({}, "stored-cli"),
    ({"cli_path": None}, "stored-cli"),
    ({"cli_path": ""}, "detected-cli"),
    ({"cli_path": "  ~/draft-cli  "}, "draft-cli"),
], ids=["omitted", "null", "automatic", "draft"])
def test_status_resolves_path_for_request_only(settings, body, selected):
    chosen_path = settings.binary.with_name(selected)
    chosen_path.touch(mode=0o700, exist_ok=True)
    response = settings.client.post(STATUS, json=body)
    assert response.status_code == 200
    assert response.json() == expected_status("ready", cli_path=str(chosen_path), version="1.0")
    settings.inspector.assert_awaited_once_with(
        {"cli": "fixture", "cli_path": str(chosen_path), "provider_id": "saved"}, False,
    )
    settings.probe.assert_not_called()
    assert read_provider(settings, "saved")["cli_path"] == str(settings.binary)


@pytest.mark.parametrize(("result", "expected"), [
    ({"status": ["unexpected"], "login_command": "login"}, expected_status("error")),
    ({"status": "unauthenticated", "login_command": "fixture login", "models": ["m"]},
     expected_status("unauthenticated", login_command="fixture login")),
    ({"status": "ready", "models": ["b", "", "a", "b", 1, None], "login_command": "login"},
     expected_status("ready", models=["b", "a"])),
    ({"status": "ready", "models": []}, expected_status("ready", models=[])),
    ({"status": "ready", "models": ["partial"], "models_error": "拉取失败"},
     expected_status("ready", models_error="拉取失败")),
])
def test_status_normalizes_inspection(settings, result, expected):
    settings.inspector.return_value = {**result, "cli_path": "/ignored"}
    response = settings.client.post(STATUS, json={"include_models": True})
    assert response.status_code == 200
    assert response.json() == {**expected, "cli_path": str(settings.binary)}
    settings.inspector.assert_awaited_once_with(
        {"cli": "fixture", "cli_path": str(settings.binary), "provider_id": "saved"}, True,
    )


@pytest.mark.parametrize(("include_models", "model_discovery"), [(False, True), (True, False)])
def test_status_omits_models_outside_discovery_contract(settings, include_models, model_discovery):
    registry = SessionRuntimeRegistry(owner_is_running=settings.running.__contains__)
    registry.register_plugin("fixture", [replace(settings.declaration, model_discovery=model_discovery)])
    settings.extensions.session_runtime_registry = registry
    settings.inspector.return_value = {"status": "ready", "models": ["m"], "models_error": "ignored"}
    response = settings.client.post(STATUS, json={"include_models": include_models})
    assert response.status_code == 200
    assert response.json() == expected_status("ready", cli_path=str(settings.binary))


def test_status_maps_plugin_exception_to_error(settings):
    settings.inspector.side_effect = RuntimeError("检测超时")
    response = settings.client.post(STATUS)
    assert response.status_code == 200
    assert response.json() == expected_status("error", cli_path=str(settings.binary), reason="检测超时")


def legacy_version(instance, *, omit, **overrides):
    old_fields = [field.name for field in fields(instance) if field.name not in omit]
    legacy_class = make_dataclass(f"Legacy{type(instance).__name__}", old_fields, frozen=True)
    return legacy_class(**{name: getattr(instance, name) for name in old_fields} | overrides)


@pytest.mark.parametrize(("result", "expected"), [
    ({"ok": True, "version": "old", "models": ["ignored"]}, expected_status("ready", version="old")),
    ({"ok": False, "reason": "旧探测失败"}, expected_status("error", reason="旧探测失败")),
])
def test_status_supports_old_declaration_and_probe(settings, result, expected):
    probe = AsyncMock(return_value=result)
    old_execution = legacy_version(settings.declaration.execution, omit={"inspect"}, probe=probe)
    old_declaration = legacy_version(
        settings.declaration, omit={"executables", "model_discovery"}, execution=old_execution,
    )
    registry = SessionRuntimeRegistry(owner_is_running=settings.running.__contains__)
    registry.register_plugin("fixture", [old_declaration])
    settings.extensions.session_runtime_registry = registry
    settings.binary.rename(settings.binary.with_name("fixture"))
    discovered = str(settings.binary.with_name("fixture"))

    response = settings.client.post(STATUS, json={"cli_path": "", "include_models": True})

    assert response.status_code == 200
    assert response.json() == {**expected, "cli_path": discovered}
    probe.assert_awaited_once_with({"cli": "fixture", "cli_path": discovered, "provider_id": "saved"}, "")
    runtimes = settings.client.get("/api/runtimes").json()["runtimes"]
    assert next(item for item in runtimes if item["cli"] == "fixture")["model_discovery"] is False
