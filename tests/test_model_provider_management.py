from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core import model_manager as model_manager_module
from src.core.model_manager import ModelManager
from src.web.api_routes import router


class _ExtensionManager:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def is_enabled(self, owner: str) -> bool:
        return self.enabled and owner == "public-api"


def _client(
    tmp_path: Path,
    monkeypatch,
    *,
    providers: dict | None = None,
    enabled: bool = True,
) -> tuple[TestClient, ModelManager]:
    config_path = tmp_path / "models_config.json"
    config_path.write_text(
        json.dumps({"providers": providers or {}}),
        encoding="utf-8",
    )
    manager = ModelManager(str(config_path))
    monkeypatch.setattr(model_manager_module, "_model_manager", manager)
    app = FastAPI()
    app.state.extension_manager = _ExtensionManager(enabled)
    app.include_router(router)
    return TestClient(app), manager


def test_model_catalog_exposes_family_controls_with_shared_provider(tmp_path, monkeypatch):
    families = ["deepseek", "mimo", "qwen", "glm", "minimax", "kimi"]
    client, manager = _client(tmp_path, monkeypatch, providers={
        "relay": {
            "name": "Shared relay",
            "provider_type": "openai_compatible",
            "base_url": "https://relay.example.test/v1",
            "models": families,
            "models_config": {family: {"provider_type": family} for family in families},
        },
    })
    response = client.get("/api/models/all")
    assert response.status_code == 200
    models = {item["model_name"]: item for item in response.json()["models"]}
    assert manager.get_provider_capabilities("relay")["reasoning_efforts"] == []
    for family, efforts in {
        "deepseek": ["low", "high", "max"], "qwen": ["low", "medium", "xhigh"],
        "glm": ["low", "high", "max"], "kimi": ["low", "high", "max"],
        "mimo": [], "minimax": [],
    }.items():
        model = models[family]
        assert model["provider_type"] == family
        assert model["reasoning_efforts"] == efforts
        if efforts:
            assert model["reasoning_control"]["field"] == "reasoning_effort"
            assert model["model_params"]["reasoning_effort"]["options"] == efforts
        else:
            assert model["reasoning_control"] is None
            assert "reasoning_effort" not in model["model_params"]


def _managed_provider() -> dict:
    return {
        "name": "DeterminFlow 公益模型",
        "provider_type": "openai_compatible",
        "base_url": "https://relay.example.test/v1",
        "api_key": "public-key",
        "models": ["public-model"],
        "models_config": {
            "public-model": {"provider_type": "openai_compatible"},
        },
        "hyperparameter_values": {},
        "error_messages": {
            "quota_exhausted": "公益模型额度已用完，请稍后再试",
            "rate_limited": "公益模型请求过于频繁，请稍后再试",
        },
        "managed_by": "public-api",
    }


def test_enabled_plugin_provider_is_read_only_for_regular_settings_requests(
    tmp_path: Path,
    monkeypatch,
) -> None:
    client, manager = _client(
        tmp_path,
        monkeypatch,
        providers={"determinflow-public": _managed_provider()},
    )

    listed = client.get("/api/model-providers")
    assert listed.status_code == 200
    assert listed.json()["providers"]["determinflow-public"]["is_managed"] is True

    assert client.put(
        "/api/model-providers/determinflow-public",
        json={"name": "Changed"},
    ).status_code == 403
    assert client.delete(
        "/api/model-providers/determinflow-public"
    ).status_code == 403
    assert client.put(
        "/api/model-providers/determinflow-public/priority"
    ).status_code == 403
    assert manager.get_provider("determinflow-public")["name"] == (
        "DeterminFlow 公益模型"
    )


def test_provider_owner_can_update_and_remove_its_managed_provider(
    tmp_path: Path,
    monkeypatch,
) -> None:
    client, manager = _client(
        tmp_path,
        monkeypatch,
        providers={"determinflow-public": _managed_provider()},
    )
    headers = {"X-DeterminFlow-Provider-Owner": "public-api"}

    updated = client.put(
        "/api/model-providers/determinflow-public",
        headers=headers,
        json={"name": "Renewed"},
    )
    assert updated.status_code == 200
    assert manager.get_provider("determinflow-public")["name"] == "Renewed"

    messages_updated = client.put(
        "/api/model-providers/determinflow-public",
        headers=headers,
        json={"error_messages": {"unknown": "公益模型调用失败，请稍后再试"}},
    )
    assert messages_updated.status_code == 200
    assert manager.get_provider("determinflow-public")["error_messages"] == {
        "unknown": "公益模型调用失败，请稍后再试",
    }

    removed = client.delete(
        "/api/model-providers/determinflow-public",
        headers=headers,
    )
    assert removed.status_code == 200
    assert manager.get_provider("determinflow-public") is None


def test_only_provider_owner_can_create_a_managed_provider(
    tmp_path: Path,
    monkeypatch,
) -> None:
    client, manager = _client(tmp_path, monkeypatch)
    payload = {
        "provider_id": "determinflow-public",
        **_managed_provider(),
    }

    assert client.post("/api/model-providers", json=payload).status_code == 403
    created = client.post(
        "/api/model-providers",
        headers={"X-DeterminFlow-Provider-Owner": "public-api"},
        json=payload,
    )
    assert created.status_code == 200
    assert manager.get_provider("determinflow-public")["managed_by"] == "public-api"
    assert manager.get_provider("determinflow-public")["error_messages"][
        "quota_exhausted"
    ] == "公益模型额度已用完，请稍后再试"


def test_managed_provider_becomes_user_mutable_when_plugin_is_disabled(
    tmp_path: Path,
    monkeypatch,
) -> None:
    client, manager = _client(
        tmp_path,
        monkeypatch,
        providers={"determinflow-public": _managed_provider()},
        enabled=False,
    )

    listed = client.get("/api/model-providers")
    assert listed.json()["providers"]["determinflow-public"]["is_managed"] is False
    removed = client.delete("/api/model-providers/determinflow-public")
    assert removed.status_code == 200
    assert manager.get_provider("determinflow-public") is None


def test_upstream_error_messages_round_trip_through_the_provider_api(tmp_path, monkeypatch) -> None:
    client, _ = _client(tmp_path, monkeypatch)
    url = "/api/model-providers/relay"

    def stored():
        saved = json.loads((tmp_path / "models_config.json").read_text(encoding="utf-8"))
        listed = client.get("/api/model-providers").json()["providers"]["relay"]
        assert listed.get("upstream_error_messages") == saved["providers"]["relay"].get("upstream_error_messages")
        return listed.get("upstream_error_messages")

    payload = {
        "provider_id": "relay", "name": "Relay", "provider_type": "openai_compatible",
        "base_url": "https://relay.example.test/v1", "models": ["public-model"],
    }
    rejected = client.post("/api/model-providers", json={**payload, "upstream_error_messages": {"": "提示"}})
    assert rejected.status_code == 400
    created = client.post("/api/model-providers", json={
        **payload, "upstream_error_messages": {"Insufficient-User-Quota": " 公共额度用完了 ", "other": "其他"},
    })
    assert created.status_code == 200
    assert stored() == {"insufficient_user_quota": "公共额度用完了", "other": "其他"}

    assert client.put(url, json={"upstream_error_messages": {"Pre-Consume": " 今日额度已用完 "}}).status_code == 200
    assert stored() == {"pre_consume": "今日额度已用完"}
    assert client.put(url, json={"name": "Renamed"}).status_code == 200
    assert stored() == {"pre_consume": "今日额度已用完"}
    assert client.put(url, json={"upstream_error_messages": {"code": " "}}).status_code == 400
    assert stored() == {"pre_consume": "今日额度已用完"}
    assert client.put(url, json={"upstream_error_messages": {}}).status_code == 200
    assert stored() == {}
