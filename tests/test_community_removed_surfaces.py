"""社区版不提供的能力：模块不存在，入口明确拒绝。"""

from __future__ import annotations

import dataclasses
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest

from src import config, extension_api, plugin_system
from src.database import DatabaseSettings
from src.extension_api import CoreRuntime
from src.extension_host import ExtensionManager
from src.extension_host.plugin_preflight import validate_plugin_checkout
from src.plugin_system import InvalidPluginPackageError


ROOT = Path(__file__).resolve().parents[1]

REMOVED_MODULES = (
    "src.plugin_system.processes",
    "src.extension_host.process_adapter",
    "src.agent.extension_sessions",
    "src.agent.extension_conversation",
    "src.agent.system_reference_context",
    "src.database.redact",
)


@pytest.mark.parametrize("name", REMOVED_MODULES)
def test_removed_modules_cannot_be_imported(name: str) -> None:
    assert importlib.util.find_spec(name) is None


def _plugin_with_process(root: Path) -> Path:
    root.mkdir(parents=True)
    (root / "extension.toml").write_text(
        """
[extension]
id = "demo"
name = "Demo"
version = "1.0.0"
api_version = "1"

[[processes]]
id = "worker"
command = ["${PYTHON}", "-m", "demo"]
""",
        encoding="utf-8",
    )
    return root


def test_plugin_process_declaration_is_rejected_at_preflight(tmp_path: Path) -> None:
    root = _plugin_with_process(tmp_path / "demo")

    with pytest.raises(
        InvalidPluginPackageError,
        match="社区版不提供这项扩展面：插件后台进程",
    ):
        validate_plugin_checkout("demo", root)


def test_already_present_plugin_with_process_is_degraded_with_reason(tmp_path: Path) -> None:
    _plugin_with_process(tmp_path / "extensions" / "demo")

    manager = ExtensionManager(tmp_path, enabled=[], discover_entry_points=False)

    state = manager.get_state("demo")
    assert state["status"] == "degraded"
    assert "社区版不提供这项扩展面：插件后台进程" in state["error"]


def test_plugin_process_types_are_gone() -> None:
    assert not hasattr(extension_api, "ExtensionProcess")
    for name in ("ProcessManager", "ProcessSpec", "ProcessHealthCheck"):
        assert not hasattr(plugin_system, name)


def _settings_keys() -> set[str]:
    return {item["key"] for item in config.CONFIG_ITEMS}


def test_product_assistant_session_facade_is_rejected() -> None:
    runtime = CoreRuntime(
        app=object(), session_manager=object(), workflow_runtime=object(),
        tool_registry=object(), event_publisher=None,
    )

    with pytest.raises(RuntimeError, match="社区版不提供这项扩展面：产品助手会话"):
        runtime.session_runtime
    with pytest.raises(TypeError):
        CoreRuntime(
            app=object(), session_manager=object(), workflow_runtime=object(),
            tool_registry=object(), event_publisher=None, session_runtime=object(),
        )


def test_product_assistant_session_settings_are_not_read() -> None:
    for key in ("EXTENSION_CONVERSATION_FEED", "DETACHED_SESSION_MAX_CONCURRENT_INVOCATIONS"):
        assert not hasattr(config, key)
        assert key not in _settings_keys()


@pytest.mark.parametrize("name,value", [
    ("DF_DATABASE_BACKEND", "postgres"),
    ("SESSION_CHECKPOINT_BACKEND", "postgres"),
    ("DF_DATABASE_POSTGRES_DSN", "postgresql://user:community-secret@127.0.0.1:1/db"),
    ("SESSION_CHECKPOINT_POSTGRES_DSN_FILE", "/run/secrets/community-secret"),
])
def test_startup_rejects_postgres_configuration(tmp_path, name, value) -> None:
    env = {key: item for key, item in os.environ.items()
           if not key.startswith(("DF_DATABASE_", "SESSION_CHECKPOINT_"))}
    env.update({name: value, "DETERMINFLOW_DATA_DIR": str(tmp_path / "data"), "PYTHON_DOTENV_DISABLED": "1"})
    result = subprocess.run([sys.executable, "-c", "import src.web_server"], cwd=ROOT, env=env,
                            capture_output=True, text=True, check=False)

    assert result.returncode != 0
    assert "社区版只支持 SQLite" in result.stderr
    assert "community-secret" not in result.stderr


def test_postgres_settings_are_not_read() -> None:
    for key in ("SESSION_CHECKPOINT_BACKEND", "SESSION_CHECKPOINT_POSTGRES_SCHEMA",
                "SESSION_CHECKPOINT_POOL_MIN_SIZE"):
        assert not hasattr(config, key)
    fields = {field.name for field in dataclasses.fields(DatabaseSettings)}
    assert fields == {"sqlite_path", "pool_max_size", "pool_timeout_seconds"}


def test_removed_drivers_and_servers_are_not_dependencies() -> None:
    for name in ("pyproject.toml", "requirements.txt", "requirements-all.txt", "requirements-dev.txt",
                 "requirements.lock", "requirements-all.lock", "requirements-dev.lock"):
        text = (ROOT / name).read_text(encoding="utf-8")
        for package in ("psycopg", "asyncpg", "langgraph-checkpoint-postgres", "gunicorn", "hindsight-client",
                        "pillow"):
            assert package not in text.lower(), f"{name}: {package}"
