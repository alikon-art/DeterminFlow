from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

from desktop.python import entrypoint
from desktop.python.entrypoint import _run_python_compatibility_mode
from desktop.python.runtime import (
    refresh_official_plugin_sources,
    seed_bundled_plugins,
    seed_user_config,
)
from desktop.scripts import build_backend as build_module
from desktop.scripts import stage_defaults as defaults_module
from desktop.scripts.install_macos_build_dependencies import (
    CLAUDE_AGENT_SDK,
    PACKAGING_TOOLS,
    build_macos_dependency_commands,
    macos_requirements,
)
from desktop.scripts.smoke_backend import _assert_single_process
from desktop.scripts.smoke_cli_sessions import install_fake_cli, shell_environment
from desktop.scripts.verify_backend import (
    CLAUDE_AGENT_SDK_VERSION,
    verify_bundled_plugins,
    verify_claude_agent_sdk_files,
    verify_defaults,
    verify_lgpl_pyte_files,
    verify_license_texts,
    verify_python_license,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_desktop_backend_bundles_anthropic_provider() -> None:
    requirements = (REPO_ROOT / "requirements.lock").read_text(encoding="utf-8")
    spec = (
        REPO_ROOT / "desktop" / "pyinstaller" / "determinflow-backend.spec"
    ).read_text(encoding="utf-8")

    assert "anthropic==0.121.0" in requirements
    assert "langchain-anthropic==1.4.1" in requirements
    assert '    "anthropic",' in spec
    assert '    "httpx",' in spec
    assert '    "langchain-anthropic",' in spec
    assert 'collect_submodules("anthropic")' in spec
    assert 'collect_submodules("langchain_anthropic")' in spec


def test_desktop_backend_ships_runtime_data_without_frontend_or_executor_worker() -> None:
    spec = (
        REPO_ROOT / "desktop" / "pyinstaller" / "determinflow-backend.spec"
    ).read_text(encoding="utf-8")

    assert "web" not in spec
    assert "executor_worker" not in spec
    assert '"src/core/tokenizers"' in spec


def test_stage_defaults_uses_sanitized_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fake_read(_repo_root: Path, relative_path: str) -> object:
        if relative_path.endswith("models_config.example.json"):
            return {"providers": {"safe": {"api_key": "${SAFE_API_KEY}"}}}
        return {"source": relative_path}

    monkeypatch.setattr(defaults_module, "_read_git_json", fake_read)
    output = tmp_path / "defaults"
    defaults_module.stage_defaults(tmp_path, output)

    assert json.loads((output / "extensions.json").read_text())["enabled"] == []
    assert json.loads((output / "mcp_servers.json").read_text()) == {
        "mcpServers": {}
    }
    plugin_source = json.loads((output / "plugin-sources.json").read_text())
    assert plugin_source["official_sources"][0]["name"] == "DeterminFlow 官方插件"
    assert plugin_source["official_sources"][0]["url"].startswith("https://github.com/")
    assert plugin_source["official_sources"][0]["mirrors"] == [
        "https://gitee.com/alikon/DeterminFlow-Plugins.git"
    ]
    assert plugin_source["official_sources"][0]["ref"] == "main"
    assert plugin_source["official_sources"][0]["registry"] == {
        "endpoints": ["https://downloads.determinflow.com/plugins/v1"],
        "public_key": "C4oDxekhIr8Czlx0zpkRx46k26KK3d1T3HIZGsIxIr0=",
    }
    assert plugin_source["community_sources"] == [
        {
            "id": "determinflow-community",
            "name": "DeterminFlow 社区插件",
            "url": "https://github.com/alikon-art/DeterminFlow-Community-Plugins.git",
            "ref": "main",
        }
    ]
    assert (output / "models_config.json").read_text() == (
        output / "models_config.example.json"
    ).read_text()
    verify_defaults(output)


def test_plaintext_api_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="明文凭据"):
        defaults_module._validate_no_plaintext_secrets(
            {"provider": {"api_key": "not-an-env-reference"}}
        )


def test_seed_user_config_preserves_existing_files(tmp_path: Path) -> None:
    defaults = tmp_path / "defaults"
    defaults.mkdir()
    (defaults / "settings.json").write_text('{"source": "default"}', encoding="utf-8")
    (defaults / "models_config.json").write_text(
        '{"providers": {}}', encoding="utf-8"
    )
    user_root = tmp_path / "user"
    existing = user_root / "config" / "settings.json"
    existing.parent.mkdir(parents=True)
    existing.write_text('{"source": "user"}', encoding="utf-8")

    created = seed_user_config(user_root, defaults)

    assert existing.read_text(encoding="utf-8") == '{"source": "user"}'
    assert user_root / "config" / "models_config.json" in created


def test_desktop_refreshes_only_core_owned_official_plugin_sources(
    tmp_path: Path,
) -> None:
    defaults = tmp_path / "defaults"
    defaults.mkdir()
    (defaults / "plugin-sources.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "official_sources": [
                    {
                        "id": "determinflow-official",
                        "url": "https://github.com/alikon-art/DeterminFlow-Plugins.git",
                        "ref": "main",
                    }
                ],
                "community_sources": [
                    {
                        "id": "determinflow-community",
                        "url": "https://github.com/alikon-art/DeterminFlow-Community-Plugins.git",
                        "ref": "main",
                    }
                ],
                "custom_sources": [],
            }
        ),
        encoding="utf-8",
    )
    user_root = tmp_path / "user"
    user_config = user_root / "config" / "plugin-sources.json"
    user_config.parent.mkdir(parents=True)
    custom = {"id": "custom", "url": "https://example.com/plugins.git"}
    user_config.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "official_sources": [
                    {
                        "id": "determinflow-official",
                        "url": "https://github.com/alikon-art/DeterminFlow-Plugins.git",
                        "ref": "v0.2.1",
                    }
                ],
                "custom_sources": [custom],
            }
        ),
        encoding="utf-8",
    )

    assert refresh_official_plugin_sources(user_root, defaults) is True
    refreshed = json.loads(user_config.read_text(encoding="utf-8"))
    assert refreshed["official_sources"][0]["ref"] == "main"
    assert refreshed["community_sources"] == [
        {
            "id": "determinflow-community",
            "url": "https://github.com/alikon-art/DeterminFlow-Community-Plugins.git",
            "ref": "main",
        }
    ]
    assert refreshed["custom_sources"] == [custom]
    assert refresh_official_plugin_sources(user_root, defaults) is False


OFFICIAL_SOURCE = "https://github.com/alikon-art/DeterminFlow-Plugins.git"


def _plugin_record(plugin_id: str, version: str, **changes: object) -> dict:
    return {
        "source": OFFICIAL_SOURCE,
        "source_kind": "git",
        "trust": "official",
        "subdirectory": f"plugins/{plugin_id}",
        "resource_prefix": plugin_id,
        "resource_prefix_override": None,
        "active_revision": {
            "commit": "a" * 40,
            "content_sha256": "b" * 64,
            "checkout": f"checkouts/{plugin_id}/{version}",
            "requested_ref": "main",
        },
        "history": [],
        "pending_action": None,
        **changes,
    }


def _write_plugins(root: Path, records: dict[str, dict]) -> None:
    """Write a plugin directory whose checkouts carry the version in their directory name."""
    for record in records.values():
        checkout = root / record["active_revision"]["checkout"]
        checkout.mkdir(parents=True)
        (checkout / "extension.toml").write_text(f'[extension]\nversion = "{checkout.name}"\n', encoding="utf-8")
    (root / "plugins.lock.json").write_text(
        json.dumps({"schema_version": 1, "plugins": records}), encoding="utf-8"
    )


def _snapshot(root: Path, **versions: str) -> Path:
    records = {name.replace("_", "-"): version for name, version in versions.items()}
    _write_plugins(root, {name: _plugin_record(name, version) for name, version in records.items()})
    (root / "release-plugins.json").write_text(
        json.dumps({"schema_version": 1, "plugins": records}), encoding="utf-8"
    )
    return root


def _user(root: Path, enabled: list[str], records: dict[str, dict] | None = None) -> Path:
    config = root / "config" / "extensions.json"
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({"enabled": enabled, "strict_startup": False}), encoding="utf-8")
    if records is not None:
        _write_plugins(root / "data" / "plugins", records)
    return root


def _installed(user_root: Path) -> dict[str, dict]:
    lock = user_root / "data" / "plugins" / "plugins.lock.json"
    return json.loads(lock.read_text(encoding="utf-8"))["plugins"]


def _enabled(user_root: Path) -> list[str]:
    return json.loads((user_root / "config" / "extensions.json").read_text(encoding="utf-8"))["enabled"]


def test_full_snapshot_merges_and_enables_plugins_only_once(tmp_path: Path) -> None:
    snapshot = _snapshot(tmp_path / "snapshot", bishu_novel="0.2.3")
    user_root = _user(tmp_path / "user", ["existing"])

    assert seed_bundled_plugins(user_root, snapshot) == ["bishu-novel"]
    assert seed_bundled_plugins(user_root, snapshot) == []
    assert _enabled(user_root) == ["existing", "bishu-novel"]
    assert _installed(user_root) == {"bishu-novel": _plugin_record("bishu-novel", "0.2.3")}


def test_full_snapshot_keeps_compatible_plugins_and_their_disabled_state(tmp_path: Path) -> None:
    snapshot = _snapshot(tmp_path / "snapshot", bishu_novel="0.2.3")
    existing = {"bishu-novel": _plugin_record("bishu-novel", "0.2.2")}
    user_root = _user(tmp_path / "user", [], existing)

    assert seed_bundled_plugins(user_root, snapshot) == []
    assert _installed(user_root) == existing
    assert _enabled(user_root) == []


def test_incompatible_public_api_left_by_an_old_full_installer_is_replaced(tmp_path: Path) -> None:
    # 2.0.0 installed over 1.1.1 Full seeded 0.1.37, which cannot store credentials.
    user_root = _user(tmp_path / "user", [])
    seed_bundled_plugins(user_root, _snapshot(tmp_path / "old", public_api="0.1.37"))
    state = user_root / "data" / "plugins" / "data" / "public-api" / "state.json"
    state.parent.mkdir(parents=True)
    state.write_text("{}", encoding="utf-8")
    config = user_root / "config" / "extensions.json"
    config.write_text(json.dumps({"enabled": [], "strict_startup": False}), encoding="utf-8")

    snapshot = _snapshot(tmp_path / "new", public_api="0.1.38")
    assert seed_bundled_plugins(user_root, snapshot) == ["public-api"]

    old = _plugin_record("public-api", "0.1.37")["active_revision"]
    assert _installed(user_root)["public-api"] == _plugin_record("public-api", "0.1.38", history=[old])
    assert (user_root / "data" / "plugins" / "checkouts" / "public-api" / "0.1.38" / "extension.toml").is_file()
    assert state.is_file()
    assert _enabled(user_root) == []
    assert seed_bundled_plugins(user_root, snapshot) == []


def test_incompatible_plugin_is_replaced_although_the_snapshot_was_merged_before(tmp_path: Path) -> None:
    snapshot = _snapshot(tmp_path / "snapshot", public_api="0.1.38")
    user_root = _user(tmp_path / "user", ["public-api"])
    seed_bundled_plugins(user_root, snapshot)
    override = _plugin_record(
        "public-api", "0.1.37", resource_prefix="mine", resource_prefix_override="mine"
    )
    _write_plugins(user_root / "data" / "plugins", {"public-api": override})

    assert seed_bundled_plugins(user_root, snapshot) == ["public-api"]
    record = _installed(user_root)["public-api"]
    assert record["active_revision"]["checkout"] == "checkouts/public-api/0.1.38"
    assert (record["resource_prefix"], record["resource_prefix_override"]) == ("mine", "mine")


@pytest.mark.parametrize("changes,version", [
    ({"source": "https://example.test/fork.git", "trust": "third_party"}, "0.1.37"),
    ({"pending_action": "remove"}, "0.1.37"),
    ({}, "0.1.39"),
], ids=["not official", "being uninstalled", "newer than the snapshot"])
def test_full_snapshot_never_replaces(tmp_path: Path, changes: dict, version: str) -> None:
    existing = {"public-api": _plugin_record("public-api", version, **changes)}
    user_root = _user(tmp_path / "user", ["public-api"], existing)

    assert seed_bundled_plugins(user_root, _snapshot(tmp_path / "new", public_api="0.1.38")) == []
    assert _installed(user_root) == existing


def test_a_later_snapshot_does_not_bring_back_an_uninstalled_plugin(tmp_path: Path) -> None:
    user_root = _user(tmp_path / "user", [])
    seed_bundled_plugins(user_root, _snapshot(tmp_path / "old", bishu_novel="0.2.2"))
    lock = user_root / "data" / "plugins" / "plugins.lock.json"
    lock.write_text(json.dumps({"schema_version": 1, "plugins": {}}), encoding="utf-8")

    snapshot = _snapshot(tmp_path / "new", bishu_novel="0.2.3", cli_agents="0.1.0")
    assert seed_bundled_plugins(user_root, snapshot) == ["cli-agents"]
    assert set(_installed(user_root)) == {"cli-agents"}


def test_bundled_plugin_verifier_rejects_empty_snapshot(tmp_path: Path) -> None:
    (tmp_path / "release-plugins.json").write_text(
        json.dumps({"schema_version": 1, "plugins": {}}), encoding="utf-8"
    )
    (tmp_path / "plugins.lock.json").write_text(
        json.dumps({"schema_version": 1, "plugins": {}}), encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="不能为空"):
        verify_bundled_plugins(tmp_path)


def test_frozen_backend_can_execute_python_workflow_scripts(tmp_path: Path) -> None:
    output = tmp_path / "result.txt"
    script = tmp_path / "workflow.py"
    script.write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "Path(sys.argv[1]).write_text('ok', encoding='utf-8')\n",
        encoding="utf-8",
    )

    assert _run_python_compatibility_mode([str(script), str(output)]) is True
    assert output.read_text(encoding="utf-8") == "ok"


def test_backend_entry_runs_only_the_tool_bridge_for_its_argument(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr("src.cli_agent.bridge_server.run", lambda: calls.append("bridge"))
    monkeypatch.setattr(entrypoint, "prepare_runtime", lambda *_args: calls.append("server"))

    assert entrypoint.main(["--cli-tool-bridge"]) == 0
    assert calls == ["bridge"]


def test_backend_entry_still_starts_the_server(monkeypatch, tmp_path: Path) -> None:
    calls = []
    monkeypatch.setattr("src.cli_agent.bridge_server.run", lambda: calls.append("bridge"))
    monkeypatch.setattr(entrypoint, "prepare_runtime", lambda *args: calls.append(args))
    monkeypatch.setattr("uvicorn.run", lambda _app, **options: calls.append(options["port"]))

    assert entrypoint.main(["--port", "8123", "--user-data-dir", str(tmp_path)]) == 0
    assert calls == [(tmp_path, 8123), 8123]


def test_tool_bridge_process_does_not_load_the_backend() -> None:
    code = (
        "import sys\n"
        "import desktop.python.entrypoint, src.cli_agent.bridge_server\n"
        "print(*sorted(name for name in sys.modules if name.split('.')[0] in ('src', 'sqlalchemy', 'langgraph')))\n"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    ).stdout.split()
    assert loaded == ["src", "src.cli_agent", "src.cli_agent.bridge_server"]


def test_desktop_backend_bundles_the_tool_bridge() -> None:
    spec = (
        REPO_ROOT / "desktop" / "pyinstaller" / "determinflow-backend.spec"
    ).read_text(encoding="utf-8")
    assert '"src.cli_agent.bridge_server"' in spec
    assert 'collect_submodules(\n    "mcp",' in spec


def test_desktop_backend_bundles_the_pinned_token_vocabulary() -> None:
    spec = (
        REPO_ROOT / "desktop" / "pyinstaller" / "determinflow-backend.spec"
    ).read_text(encoding="utf-8")
    assert '(str(core_tokenizers), "src/core/tokenizers")' in spec


def test_runtime_config_consumers_follow_redirected_config_dir(tmp_path: Path) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    for name, payload in {
        "compression_config.json": {"general": {"enabled": True}},
        "mcp_servers.json": {"mcpServers": {}},
        "user_injection_config.json": {"sections": []},
    }.items():
        (config_dir / name).write_text(json.dumps(payload), encoding="utf-8")

    environment = os.environ.copy()
    environment["DETERMINFLOW_CONFIG_DIR"] = str(config_dir)
    code = (
        "from pathlib import Path\n"
        "from src.compression.config import CompressionConfigManager\n"
        "from src.mcp.client import MCPClient\n"
        "from src.web.api_routes import USER_INJECTION_CONFIG_FILE\n"
        f"expected = Path({str(config_dir)!r}).resolve()\n"
        "assert Path(CompressionConfigManager._DEFAULT_CONFIG_PATH).parent == expected\n"
        "assert MCPClient()._resolve_config_path() == expected / 'mcp_servers.json'\n"
        "assert USER_INJECTION_CONFIG_FILE == expected / 'user_injection_config.json'\n"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=environment,
        check=True,
    )


@pytest.mark.parametrize("machine", ["arm64", "x86_64"])
def test_macos_build_dependencies_are_resolved_for_macos_11(
    tmp_path: Path, machine: str,
) -> None:
    python = tmp_path / "venv" / "bin" / "python"
    wheelhouse = tmp_path / "wheelhouse"
    download, install = build_macos_dependency_commands(
        tmp_path / "requirements.txt",
        wheelhouse,
        machine=machine,
        python_executable=python,
        python_version="3.11",
    )

    assert download[:4] == [str(python), "-m", "pip", "download"]
    assert download[download.index("--platform") + 1] == f"macosx_11_0_{machine}"
    assert download[download.index("--python-version") + 1] == "3.11"
    assert "--only-binary=:all:" in download
    assert install[:4] == [str(python), "-m", "pip", "install"]
    assert "--no-index" in install
    assert install[install.index("--find-links") + 1] == str(wheelhouse)
    assert "pyinstaller==6.21.0" in install
    assert "pytest==9.1.1" in install
    assert CLAUDE_AGENT_SDK in install


def test_only_intel_macs_get_the_last_cryptography_with_an_intel_wheel() -> None:
    locked = (REPO_ROOT / "requirements.lock").read_text(encoding="utf-8")
    intel = macos_requirements(locked, "x86_64")

    assert macos_requirements(locked, "arm64") == locked
    assert [line for line in intel.splitlines() if line not in locked.splitlines()] == ["cryptography==48.0.1"]
    assert len(intel.splitlines()) == len(locked.splitlines())
    with pytest.raises(RuntimeError, match="cryptography"):
        macos_requirements("httpx==1.0\n", "x86_64")


def test_backend_smoke_requires_the_single_process_executor() -> None:
    _assert_single_process({"workflow_executor": {"mode": "inline", "members": []}})
    with pytest.raises(RuntimeError, match="single-process"):
        _assert_single_process({"workflow_executor": {"mode": "process", "members": []}})
    with pytest.raises(RuntimeError, match="workflow_executor"):
        _assert_single_process({})


def test_desktop_backend_bundles_the_claude_agent_sdk_without_collecting_its_program() -> None:
    spec = (
        REPO_ROOT / "desktop" / "pyinstaller" / "determinflow-backend.spec"
    ).read_text(encoding="utf-8")
    readme = (REPO_ROOT / "desktop" / "README.md").read_text(encoding="utf-8")

    assert '    "claude-agent-sdk",' in spec
    assert 'collect_submodules("claude_agent_sdk")' in spec
    assert "collect_all" not in spec and "collect_data_files" not in spec
    assert all(pin in readme for pin in (*PACKAGING_TOOLS, CLAUDE_AGENT_SDK))


@pytest.mark.parametrize("version", ["3.43.2", "3.50.4", "3.51.2"])
def test_packaging_refuses_a_python_with_an_unfixed_sqlite(version: str) -> None:
    with pytest.raises(RuntimeError, match=rf"SQLite {version}.*uv 安装的 Python {build_module.BUILD_PYTHON}"):
        build_module.check_build_python(version)


def test_packaging_accepts_a_python_with_a_fixed_sqlite() -> None:
    build_module.check_build_python("3.53.1")


def test_packaging_requires_the_pinned_claude_agent_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build_module.metadata, "version", lambda _name: CLAUDE_AGENT_SDK_VERSION)
    build_module.check_claude_agent_sdk()
    monkeypatch.setattr(build_module.metadata, "version", lambda _name: "0.0.1")
    with pytest.raises(RuntimeError, match="claude-agent-sdk 应为 .*实际为 0.0.1"):
        build_module.check_claude_agent_sdk()


def test_packaging_refuses_a_plugin_that_pins_another_dependency_version(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr("src.plugin_system.dependencies.metadata.version", lambda _name: CLAUDE_AGENT_SDK_VERSION)
    requirements = tmp_path / "checkouts" / "cli-agents" / "commit-digest" / "requirements.txt"
    requirements.parent.mkdir(parents=True)

    requirements.write_text(f"{CLAUDE_AGENT_SDK}\n", encoding="utf-8")
    build_module.check_plugin_requirements(tmp_path)

    requirements.write_text("claude-agent-sdk==0.0.1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="cli-agents 的要求不一致: claude-agent-sdk==0.0.1"):
        build_module.check_plugin_requirements(tmp_path)


def test_backend_verifier_refuses_the_bundled_claude_code_program(tmp_path: Path) -> None:
    metadata_dir = tmp_path / "_internal" / f"claude_agent_sdk-{CLAUDE_AGENT_SDK_VERSION}.dist-info"
    with pytest.raises(RuntimeError, match="缺少 claude-agent-sdk 的包信息"):
        verify_claude_agent_sdk_files(tmp_path)

    (metadata_dir / "licenses").mkdir(parents=True)
    (metadata_dir / "METADATA").write_text("", encoding="utf-8")
    (metadata_dir / "licenses" / "LICENSE").write_text("", encoding="utf-8")
    verify_claude_agent_sdk_files(tmp_path)

    program = tmp_path / "_internal" / "claude_agent_sdk" / "_bundled" / "claude"
    program.parent.mkdir(parents=True)
    program.write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError, match="不能分发: .*_bundled/claude"):
        verify_claude_agent_sdk_files(tmp_path)


def test_cli_session_smoke_uses_only_the_stand_in(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    program = install_fake_cli(tmp_path / "fake cli")
    version = subprocess.run([str(program), "-v"], check=True, capture_output=True, text=True).stdout
    assert version.endswith("(Claude Code)\n")

    for name in ("ANTHROPIC_API_KEY", "CLAUDE_CONFIG_DIR", "DF_CLAUDE_HOME", "DETERMINFLOW_DATA_DIR"):
        monkeypatch.setenv(name, "user")
    environment = shell_environment(tmp_path / "backend" / "determinflow-backend", tmp_path / "home")
    assert "user" not in environment.values()
    assert environment["HOME"] == environment["USERPROFILE"] == str(tmp_path / "home")
    assert environment["CLI_AGENT_SESSIONS_ENABLED"] == "true"


def test_cli_session_smoke_makes_a_windows_program_of_the_stand_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    class ScriptMaker:
        """Like the one pip ships: only a script that starts with a Python shebang becomes an .exe."""

        def __init__(self, source: str, target: str) -> None:
            self.source, self.target = Path(source), Path(target)

        def make(self, name: str) -> None:
            script = (self.source / name).read_bytes()
            is_python = re.match(rb"#!.*pythonw?[0-9.]*([ \t].*)?\n", script)
            (self.target / name).with_suffix(".exe" if is_python else ".py").write_bytes(script)

    scripts = types.ModuleType("pip._vendor.distlib.scripts")
    scripts.ScriptMaker = ScriptMaker
    for name in ("pip", "pip._vendor", "pip._vendor.distlib"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, scripts.__name__, scripts)
    monkeypatch.setattr(sys, "platform", "win32")

    program = install_fake_cli(tmp_path / "fake cli")

    assert program.name == "claude.exe"
    assert program.is_file()


def _install_distribution(root: Path, name: str, version: str, files: dict[str, str]) -> Path:
    info = root / f"{name}-{version}.dist-info"
    contents = {
        f"{info.name}/METADATA": f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n",
        **{path.replace("@", info.name): text for path, text in files.items()},
    }
    for path, text in contents.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text, encoding="utf-8")
    (info / "RECORD").write_text("".join(f"{path},,\n" for path in contents), encoding="utf-8")
    return info


def test_packaging_carries_license_texts_of_exactly_the_bundled_distributions(tmp_path: Path) -> None:
    root = tmp_path / "site-packages"
    _install_distribution(root, "used", "1.0", {"used/__init__.py": "", "@/licenses/LICENSE": "x", "@/NOTICE": "x"})
    _install_distribution(root, "unused", "1.0", {"unused.py": "", "@/licenses/LICENSE": "x"})
    vendor = root / "used" / "_vendor"
    _install_distribution(vendor, "inner", "2.0", {"inner.py": "", "@/COPYING": "x"})
    _install_distribution(vendor, "idle", "2.0", {"idle.py": "", "@/LICENSE": "x"})
    unused_metadata = ("unused-1.0.dist-info/METADATA", str(root / "unused-1.0.dist-info" / "METADATA"), "DATA")
    own_data = ("config/a.json", str(tmp_path / "a.json"), "DATA")
    collected = [
        ("used", str(root / "used" / "__init__.py"), "PYMODULE"),
        ("used._vendor.inner", str(vendor / "inner.py"), "PYMODULE"),
    ]

    datas = build_module.with_distribution_licenses(collected, [own_data, unused_metadata], [str(root)])

    assert datas[0] == own_data
    assert sorted(Path(name).as_posix() for name, _source, _kind in datas[1:]) == [
        "used-1.0.dist-info/METADATA",
        "used-1.0.dist-info/NOTICE",
        "used-1.0.dist-info/licenses/LICENSE",
        "used/_vendor/inner-2.0.dist-info/COPYING",
        "used/_vendor/inner-2.0.dist-info/METADATA",
    ]

    (root / "stray.py").write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError, match="属于哪个 Python 包.*stray"):
        build_module.with_distribution_licenses([("stray", str(root / "stray.py"), "PYMODULE")], [], [str(root)])


def test_backend_verifier_requires_the_license_texts(tmp_path: Path) -> None:
    internal = tmp_path / "_internal"
    notices = tmp_path / "THIRD_PARTY_NOTICES.md"
    notices.write_text(
        "| 组件 | 版本 | 许可证 | 源码 |\n|---|---|---|---|\n| py.te | 0.8.2 | LGPL-3.0 | <https://example.invalid> |\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="py.te 应为 0.8.2，产物里是 没有许可证全文"):
        verify_license_texts(tmp_path, notices)

    info = _install_distribution(internal, "py_te", "0.8.1", {"@/licenses/LICENSE": "text"})
    with pytest.raises(RuntimeError, match="py.te 应为 0.8.2，产物里是 0.8.1"):
        verify_license_texts(tmp_path, notices)

    (info / "METADATA").write_text("Metadata-Version: 2.4\nName: py_te\nVersion: 0.8.2\n", encoding="utf-8")
    verify_license_texts(tmp_path, notices)

    # A notice file is not a license text.
    _install_distribution(internal, "other", "3.0", {"@/licenses/NOTICE": "text"})
    with pytest.raises(RuntimeError, match="没有许可证全文: other 3.0"):
        verify_license_texts(tmp_path, notices)


def test_backend_verifier_reads_every_dependency_in_the_notices() -> None:
    from desktop.scripts.verify_backend import _NOTICE_ROW

    text = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    versions = dict(_NOTICE_ROW.findall(text))
    assert set(versions) == {
        "certifi", "claude-agent-sdk", "orjson", "pyinstaller", "pyinstaller-hooks-contrib", "pyte", "tqdm",
    }
    for pin in (*PACKAGING_TOOLS, CLAUDE_AGENT_SDK):
        name, version = pin.split("==")
        assert versions[name] == version


def test_supplied_license_texts_match_the_locked_versions() -> None:
    sources = json.loads((build_module.SUPPLIED_LICENSES / "sources.json").read_text(encoding="utf-8"))
    locked = dict(
        line.split("==") for line in (REPO_ROOT / "requirements.lock").read_text(encoding="utf-8").split() if "==" in line
    )
    notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")

    assert set(sources) == {"langchain-core", "langsmith", "pyte"}
    for name in sources:
        path = build_module.supplied_license(name, locked[name])
        assert path is not None and "copyright (" in path.read_text(encoding="utf-8").lower()
        assert f"`{name}` {locked[name]}" in notices
    assert build_module.supplied_license("httpx", "1") is None
    with pytest.raises(RuntimeError, match="langsmith 的版本是 99.0.*重新取 LICENSE"):
        build_module.supplied_license("langsmith", "99.0")


def test_packaging_adds_the_supplied_license_to_the_distribution(tmp_path: Path) -> None:
    root = tmp_path / "site-packages"
    sources = json.loads((build_module.SUPPLIED_LICENSES / "sources.json").read_text(encoding="utf-8"))
    langsmith_version = sources["langsmith"]["version"]
    pyte_version = sources["pyte"]["version"]
    _install_distribution(root, "langsmith", langsmith_version, {"langsmith.py": ""})
    _install_distribution(root, "pyte", pyte_version, {"pyte/__init__.py": "", "@/LICENSE": "lgpl"})

    datas = build_module.with_distribution_licenses(
        [
            ("langsmith", str(root / "langsmith.py"), "PYMODULE"),
            ("pyte/__init__.py", str(root / "pyte" / "__init__.py"), "DATA"),
        ],
        [],
        [str(root)],
    )

    targets = {Path(name).as_posix(): source for name, source, _kind in datas}
    assert targets[f"langsmith-{langsmith_version}.dist-info/licenses/LICENSE"] == str(
        build_module.SUPPLIED_LICENSES / "langsmith" / "LICENSE"
    )
    assert targets[f"pyte-{pyte_version}.dist-info/licenses/COPYING.GPL3"] == str(
        build_module.SUPPLIED_LICENSES / "pyte" / "COPYING.GPL3"
    )
    assert f"pyte-{pyte_version}.dist-info/LICENSE" in targets


def test_backend_verifier_requires_the_python_license(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="缺少 Python 的许可证全文"):
        verify_python_license(tmp_path)
    target = tmp_path / "_internal" / "licenses" / "python" / "LICENSE.txt"
    target.parent.mkdir(parents=True)
    target.write_bytes(build_module.python_license_file().read_bytes())
    with pytest.raises(RuntimeError, match="缺少 Python 静态链接第三方库的许可证全文"):
        verify_python_license(tmp_path)
    third_party = target.parent / "THIRD_PARTY_LICENSES.txt"
    third_party.write_text("OpenSSL only", encoding="utf-8")
    with pytest.raises(RuntimeError, match="缺少条目"):
        verify_python_license(tmp_path)
    third_party.write_bytes(build_module.python_third_party_licenses_file().read_bytes())
    verify_python_license(tmp_path)


def test_backend_verifier_requires_replaceable_lgpl_pyte_and_full_gpl_text(tmp_path: Path) -> None:
    spec = (REPO_ROOT / "desktop" / "pyinstaller" / "determinflow-backend.spec").read_text(encoding="utf-8")
    assert 'module_collection_mode={"pyte": "py"}' in spec

    with pytest.raises(RuntimeError, match="未将 LGPL 组件 pyte 作为可替换源文件"):
        verify_lgpl_pyte_files(tmp_path)

    internal = tmp_path / "_internal"
    pyte_init = internal / "pyte" / "__init__.py"
    pyte_init.parent.mkdir(parents=True)
    pyte_init.write_text("", encoding="utf-8")
    info = _install_distribution(
        internal,
        "pyte",
        "0.8.2",
        {"@/LICENSE": "GNU LESSER GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n"},
    )
    with pytest.raises(RuntimeError, match="必须同时包含 LGPL-3.0 与 GNU GPL-3.0 全文"):
        verify_lgpl_pyte_files(tmp_path)

    (info / "licenses").mkdir()
    (info / "licenses" / "COPYING.GPL3").write_bytes(
        (build_module.SUPPLIED_LICENSES / "pyte" / "COPYING.GPL3").read_bytes()
    )
    verify_lgpl_pyte_files(tmp_path)
