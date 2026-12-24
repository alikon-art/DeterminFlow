"""The community edition ships without the server-product integrations."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

import pytest

from src.extension_api.models import ExtensionManifest
from src.extension_api.registrar import ExtensionContributions, ExtensionRegistrar
from src.extension_host.manager import ExtensionManager
from src.extension_host.plugin_preflight import validate_plugin_checkout
from src.plugin_system import InvalidPluginPackageError
from src.workflow.runtime import WorkflowRuntimeFacade

ROOT = Path(__file__).resolve().parents[1]
REFUSAL = "社区版不提供这项扩展面"


def _plugin(root: Path, *, capabilities: str = "[]", register: str = "pass") -> Path:
    root.mkdir(parents=True)
    module = f"{root.name.replace('-', '_')}_backend"
    (root / "extension.toml").write_text(
        f'[extension]\nid = "{root.name}"\nname = "Demo"\nversion = "1.0.0"\n'
        f'backend = "{module}:Extension"\ncapabilities = {capabilities}\n',
        encoding="utf-8",
    )
    (root / f"{module}.py").write_text(
        "class Extension:\n"
        f"    def register(self, registrar):\n        {register}\n"
        "    async def start(self, runtime):\n        pass\n"
        "    async def stop(self):\n        pass\n",
        encoding="utf-8",
    )
    return root


def _load(tmp_path: Path, extension_id: str) -> dict:
    manager = ExtensionManager(
        base_dir=tmp_path,
        enabled=[extension_id],
        discover_entry_points=False,
    )
    return manager.get_state(extension_id)


@pytest.mark.parametrize("module", [
    "src.memory",
    "src.workflow.task_meter",
    "src.workflow.script_grants",
    "src.workspace",
    "src.core.workspace_image",
    "src.mcp.remote_tools",
    "src.web.worker",
    "src.development_config",
    "src.core.model_response_billing",
    "src.core.inference_context",
])
def test_removed_modules_cannot_be_imported(module):
    assert importlib.util.find_spec(module) is None


@pytest.mark.parametrize("path", [
    "scripts/mcp_conformance_check.py",
    "tests/mcp_remote_tool_server.py",
])
def test_removed_remote_tool_helpers_do_not_return_with_a_merge(path):
    assert not (ROOT / path).exists()


@pytest.mark.parametrize("prefix", ["/api/memory", "/api/workspace/settings"])
def test_removed_routes_are_not_served(prefix):
    from src.web_server import app

    assert app.openapi()["paths"]
    assert not [path for path in app.openapi()["paths"] if path.startswith(prefix)]


@pytest.mark.parametrize("name", [
    "memory_settings.json",
    "DETERMINFLOW_MEMORY_CALLBACK",
    "workspace_settings.json",
    "DETERMINFLOW_DEVELOPMENT_MODEL_PROVIDER_SOURCE",
    "X-Newapi-Billing-Receipt",
])
def test_removed_settings_are_not_read(name):
    sources = [*(ROOT / "src").rglob("*.py"), ROOT / "run.py", ROOT / ".env.example"]
    assert not [path for path in sources if name in path.read_text(encoding="utf-8")]


@pytest.mark.parametrize("capability,surface", [
    ("memory.provider", "记忆"),
    ("workspace.provider", "持久工作区"),
])
def test_declared_capability_is_refused_at_preflight_and_registration(tmp_path, capability, surface):
    root = _plugin(tmp_path / "extensions" / "demo-declares", capabilities=f'["agent.tools", "{capability}"]')
    expected = f"{REFUSAL}：{surface}（{capability}）"

    with pytest.raises(InvalidPluginPackageError) as refused:
        validate_plugin_checkout("demo-declares", root)
    assert expected in str(refused.value)

    state = _load(tmp_path, "demo-declares")
    assert state["status"] == "degraded"
    assert expected in state["error"]


@pytest.mark.parametrize("method,surface", [
    ("add_memory_provider", "记忆"),
    ("add_memory_scope_authorizer", "记忆"),
    ("add_memory_capacity_guard", "记忆"),
    ("add_workspace_provider", "持久工作区"),
    ("add_workspace_scope_authorizer", "持久工作区"),
    ("add_middleware", "插件中间件"),
    ("add_model_call_meter", "模型调用计量"),
    ("add_inference_context_provider", "推理上下文"),
])
def test_removed_registration_method_is_refused_by_name(tmp_path, method, surface):
    # Plugin backends share sys.modules, so each case needs its own module name.
    extension_id = method.replace("_", "-")
    _plugin(tmp_path / "extensions" / extension_id, register=f"registrar.{method}(object())")

    state = _load(tmp_path, extension_id)
    assert state["status"] == "degraded"
    assert f"{REFUSAL}：{surface}（{method}）" in state["error"]


def test_plugin_may_probe_for_a_removed_method():
    registrar = ExtensionRegistrar(ExtensionManifest("demo", "Demo", "1"), ExtensionContributions())
    assert not hasattr(registrar, "add_memory_provider")
    with pytest.raises(AttributeError, match="has no attribute 'add_unknown'"):
        registrar.add_unknown


def test_running_plugin_router_is_served_without_plugin_middleware(tmp_path):
    from fastapi.testclient import TestClient

    from src.web_server import create_app
    from tests._extension_host_support import _runtime

    root = _plugin(tmp_path / "extensions" / "demo-routed", register="registrar.add_router(router)")
    backend = root / "demo_routed_backend.py"
    backend.write_text(
        "from fastapi import APIRouter\nrouter = APIRouter()\n"
        "@router.get('/api/demo-routed/ping')\nasync def ping():\n    return {'ok': True}\n"
        + backend.read_text(encoding="utf-8"), encoding="utf-8")
    manager = ExtensionManager(base_dir=tmp_path, enabled=["demo-routed"], discover_entry_points=False)
    client = TestClient(create_app(manager), base_url="http://127.0.0.1")

    assert client.get("/api/demo-routed/ping").status_code == 503
    asyncio.run(manager.start(_runtime()))
    assert client.get("/api/demo-routed/ping").json() == {"ok": True}


@pytest.mark.parametrize("method,surface", [
    ("resume_checkpoint_session", "检查点会话控制"),
    ("stop_checkpoint_session", "检查点会话控制"),
    ("checkpoint_session_status", "检查点会话控制"),
    ("wait_for_task_update", "等待任务更新"),
])
def test_removed_workflow_runtime_method_is_refused_by_name(method, surface):
    runtime = WorkflowRuntimeFacade(object())

    assert not hasattr(runtime, method)
    with pytest.raises(AttributeError) as refused:
        getattr(runtime, method)
    assert str(refused.value) == f"{REFUSAL}：{surface}（{method}）"


TASK_OPTIONS = [
    ("node_model_overrides", {"writer": "provider:model"}, "任务级模型配置"),
    ("node_model_params_overrides", {"writer": {"temperature": 0.4}}, "任务级模型配置"),
    ("execution_budget", {"limits": {"max_calls": 1}}, "任务级执行预算"),
]


@pytest.mark.parametrize("option,value,surface", TASK_OPTIONS)
def test_removed_task_option_is_refused_by_the_plugin_facade(option, value, surface):
    # The manager is never reached.
    with pytest.raises(ValueError) as refused:
        WorkflowRuntimeFacade(object()).create_task("wf-demo", **{option: value})
    assert str(refused.value) == f"{REFUSAL}：{surface}（{option}）"


def test_plugin_facade_still_rejects_unknown_task_options():
    with pytest.raises(TypeError, match="unexpected keyword argument 'unknown'"):
        WorkflowRuntimeFacade(object()).create_task("wf-demo", unknown=1)


@pytest.mark.parametrize("option,value,surface", TASK_OPTIONS)
@pytest.mark.parametrize("empty", [False, True])
def test_removed_task_option_is_refused_by_the_task_request(option, value, surface, empty):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.web.workflow_routes import router

    # Without a workflow manager, reaching the handler would be a different error.
    app = FastAPI()
    app.include_router(router)
    response = TestClient(app).post(
        "/api/workflows/wf-demo/tasks", json={"parameter_values": {}, option: None if empty else value})

    assert response.status_code == 422
    assert f"{REFUSAL}：{surface}（{option}）" in response.json()["detail"][0]["msg"]
