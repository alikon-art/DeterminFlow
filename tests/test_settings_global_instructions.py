"""设置改版后端：全局指令 determinflow.md 与设置目录。"""
from __future__ import annotations

import copy
import inspect
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.agent.definition import AgentDefinition
from src.cli_agent.session_factory import build_append_prompt
from src.core.token_count import count_text
from src.extension_api.registrar import OwnedPath
from src.prompts.global_instructions import (
    CONTENT_LIMIT,
    MIGRATION_ID,
    SECTION_CONTENT,
    SECTION_NAME,
    migrate_global_instructions,
)
from src.prompts.manager import PromptManager
from src.prompts.orchestrator import PromptOrchestrator
from src.prompts.placeholders import should_skip_section
from src.prompts.system_variables import get_system_variable_description
from src.resources.layered_json import LayeredJsonConfig
from src.session.prompt_builder import PromptBuilder
from src.settings.about import about_commit, about_payload, clear_about_commit_cache
from src.settings.catalog import list_settings_sections
from src.settings.routes import router
from src.terminal.shell import shell_environment
from src.workflow.runtime import (
    build_effective_agent_definition,
    effective_agent_definition_sha256,
)

REPO_ROOT = Path(__file__).parents[1]
PROMPTS_FILE = REPO_ROOT / "config" / "prompts_config.json"
SETTINGS_FILE = REPO_ROOT / "config" / "settings.json"
SENTINEL = "DF_GLOBAL_SENTINEL_9f3a"
REMOVED_SECTION_IDS = ("appearance", "conversation", "desktop", "roundtable", "system")
CATALOG = (
    ("general", "通用", 10),
    ("models", "模型", 30),
    ("instructions", "全局指令", 32),
    ("prompts", "提示词", 34),
    ("agent", "智能体", 40),
    ("coding", "编码工具", 60),
    ("compression", "上下文压缩", 70),
    ("storage", "存储", 100),
    ("about", "关于", 900),
)
REMOVED_CONFIG_KEYS = (
    "ROUNDTABLE_MAX_ROUNDS",
    "ROUNDTABLE_SEAT_MAX_TOOL_ROUNDS",
    "ROUNDTABLE_DEFAULT_STRATEGY",
    "ROUNDTABLE_COMPRESSOR_ENABLED",
    "ROUNDTABLE_COMPRESSOR_WINDOW",
    "ROUNDTABLE_COMPRESSOR_INTERVAL",
    "MAX_CONTEXT_TOKENS",
)
LABELS = {
    "CODING_TOOLS_ENABLED": "启用编码工具",
    "CODING_PATH_SANDBOX_ENABLED": "只允许读写工作目录内的文件",
    "CODING_CMD_BLACKLIST": "需要审批的命令",
    "CODING_CMD_WHITELIST": "免审批的命令",
    "CODING_WORKSPACE_BASE": "存储位置",
    "CODING_MAX_FILE_SIZE": "单个文件上限",
    "CODING_WORKSPACE_MAX_SIZE": "工作目录上限",
    "CODING_WORKSPACE_COPY_ON_CREATE": "创建子会话时复制主会话工作目录",
    "CODING_WORKSPACE_COPY_EXCLUDES": "复制时排除",
    "AGENT_MESSAGE_HEADER": "消息标头模板",
    "SESSION_HISTORY_MAX_ENTRIES": "历史会话保留数",
    "ROUNDTABLE_MAX_IDLE_CYCLES": "圆桌主持人最大空闲循环",
}


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _section(name: str, content: str, order: int, **extra) -> dict:
    section = {
        "name": name,
        "content": content,
        "order": order,
        "enabled": True,
        "workflow_only": False,
        "chat_only": False,
        "cache_break": False,
        "cache_break_reason": "",
    }
    section.update(extra)
    return section


def _prompt_manager(path: Path, store=None) -> PromptManager:
    return PromptManager(
        path,
        path.parent / f"{path.stem}-cache.json",
        path.parent / f"{path.stem}-history.json",
        config_store=store,
    )


def _use_instructions_file(monkeypatch, path: Path) -> None:
    monkeypatch.setattr(
        "src.prompts.global_instructions.global_instructions_path",
        lambda: path,
    )


def _render(manager: PromptManager, template: str, *, workflow: bool) -> str:
    orchestrator = PromptOrchestrator(manager)
    if template == "main":
        return orchestrator.build_effective_prompt(
            agent_type="main",
            prompt_template="main",
            include_skills=False,
            include_rules=False,
            is_workflow=workflow,
        )
    return orchestrator.build_sub_agent_prompt(
        agent_type="subagent",
        prompt_template=template,
        include_skills=False,
        include_rules=False,
        is_workflow_node=workflow,
    )


def _definition(agent_type: str, template: str) -> AgentDefinition:
    return AgentDefinition(
        agent_type=agent_type,
        description="",
        prompt_template=template,
        tools=[],
        disallowed_tools=[],
        model="openai:test",
        include_skills=False,
        include_rules=False,
    )


class _Models:
    def get_provider(self, provider_id: str) -> dict:
        return {"name": provider_id}

    def get_default_params(self) -> dict:
        return {}

    def get_retry_config(self) -> dict:
        return {}


class _Agents:
    def __init__(self, configs: dict):
        self.configs = configs

    def get_all_agents(self) -> dict:
        return dict(self.configs)


def _client(manager: PromptManager, agents: dict) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.state.prompt_manager = manager
    app.state.agent_config_manager = _Agents(agents)
    app.state.extension_manager = SimpleNamespace(plugin_management=None)
    return TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))


def _base_prompts() -> dict:
    return {
        "version": "1.0",
        "last_updated": "2020-01-01T00:00:00+00:00",
        "agents": {
            "main": {"sections": [
                _section("intro", "main-base", 1),
                _section("chat_note", "main-chat", 2, chat_only=True),
            ]},
            "subagent": {"sections": [
                _section("intro", "sub-base", 4),
                _section("chat_note", "sub-chat", 5, chat_only=True),
            ]},
            "custom": {"sections": [_section("intro", "custom-base", 3)]},
            "unused": {"sections": [_section("intro", "unused", 0)]},
            "compressor": {"sections": [_section("intro", "compress", 0)]},
            "cli_adapter": {"sections": [_section("intro", "cli", 0)]},
        },
    }


def test_system_variable_and_empty_section_skip() -> None:
    assert get_system_variable_description("determinflow_md") == "全局指令（determinflow.md 的内容）"
    assert should_skip_section("global_instructions", {"determinflow_md": " \n"}) is True
    assert should_skip_section("global_instructions", {"determinflow_md": "保留"}) is False


def test_default_prompt_config_appends_global_instructions() -> None:
    config = json.loads(PROMPTS_FILE.read_text(encoding="utf-8"))
    assert config["migrations"] == [MIGRATION_ID]
    main_sections = config["agents"]["main"]["sections"]
    sub_sections = config["agents"]["subagent"]["sections"]
    assert main_sections[-2]["name"] == "session_interaction_tools"
    assert main_sections[-2]["order"] == 19
    assert sub_sections[-2]["name"] == "session_meta"
    assert sub_sections[-2]["order"] == 7
    for section, order in ((main_sections[-1], 20), (sub_sections[-1], 8)):
        assert section["name"] == SECTION_NAME
        assert section["content"] == SECTION_CONTENT
        assert section["order"] == order
        assert section["enabled"] is True
        assert section["chat_only"] is True
        assert section["workflow_only"] is False
        assert section["token_estimate"] == 12
        assert section["token_estimate"] == count_text(section["content"])
    for name in ("compressor", "cli_adapter"):
        assert all(
            section.get("name") != SECTION_NAME
            for section in config["agents"][name]["sections"]
        )


def test_empty_or_missing_global_file_matches_prompt_before_section(tmp_path, monkeypatch) -> None:
    current = json.loads(PROMPTS_FILE.read_text(encoding="utf-8"))
    previous = copy.deepcopy(current)
    previous.pop("migrations", None)
    for template in previous["agents"].values():
        template["sections"] = [
            section for section in template.get("sections", [])
            if section.get("name") != SECTION_NAME
        ]
    before_path = tmp_path / "before.json"
    after_path = tmp_path / "after.json"
    _write_json(before_path, previous)
    _write_json(after_path, current)
    instructions = tmp_path / "determinflow.md"
    _use_instructions_file(monkeypatch, instructions)
    before = _prompt_manager(before_path)
    after = _prompt_manager(after_path)

    def compare() -> None:
        for template in ("main", "subagent"):
            for workflow in (False, True):
                assert _render(before, template, workflow=workflow) == _render(
                    after, template, workflow=workflow,
                )

    compare()
    instructions.write_text(" \n\t", encoding="utf-8")
    compare()


def test_global_instruction_text_enters_chat_prompt_and_skips_workflow(tmp_path, monkeypatch) -> None:
    current = json.loads(PROMPTS_FILE.read_text(encoding="utf-8"))
    previous = copy.deepcopy(current)
    previous.pop("migrations", None)
    for template in previous["agents"].values():
        template["sections"] = [
            section for section in template.get("sections", [])
            if section.get("name") != SECTION_NAME
        ]
    _write_json(tmp_path / "before.json", previous)
    after_path = tmp_path / "after.json"
    _write_json(after_path, current)
    before = _prompt_manager(tmp_path / "before.json")
    after = _prompt_manager(after_path)
    instructions = tmp_path / "determinflow.md"
    instructions.write_text(f"请始终使用{SENTINEL}\n", encoding="utf-8")
    _use_instructions_file(monkeypatch, instructions)

    for template in ("main", "subagent"):
        chat = _render(after, template, workflow=False)
        workflow = _render(after, template, workflow=True)
        assert SENTINEL in chat
        assert "## 全局指令" in chat
        assert SENTINEL not in workflow
        assert workflow == _render(before, template, workflow=True)

    from src.agent.session import AgentSession

    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    session = AgentSession(
        session_id="cli-1",
        session_type="main",
        agent_type="main",
        workspace_path=str(tmp_path),
        system_prompt=_render(after, "main", workflow=False),
    )
    append_prompt = build_append_prompt(
        PromptBuilder(after),
        session,
        SimpleNamespace(description="主代理"),
        [],
    )
    assert SENTINEL in append_prompt


def test_migration_runs_once_and_constructor_does_not_migrate(tmp_path, monkeypatch) -> None:
    _use_instructions_file(monkeypatch, tmp_path / "determinflow.md")
    path = tmp_path / "prompts.json"
    _write_json(path, _base_prompts())
    original = path.read_bytes()
    constructed = _prompt_manager(path)
    assert path.read_bytes() == original
    assert SECTION_NAME not in path.read_text(encoding="utf-8")

    assert migrate_global_instructions(constructed) is True
    migrated = json.loads(path.read_text(encoding="utf-8"))
    assert migrated["migrations"] == [MIGRATION_ID]
    assert migrated["agents"]["main"]["sections"][-1]["name"] == SECTION_NAME
    assert migrated["agents"]["main"]["sections"][-1]["order"] == 3
    assert migrated["agents"]["main"]["sections"][-1]["chat_only"] is True
    assert migrated["agents"]["subagent"]["sections"][-1]["order"] == 6
    assert migrated["agents"]["compressor"]["sections"] == _base_prompts()["agents"]["compressor"]["sections"]
    assert migrated["agents"]["custom"]["sections"] == _base_prompts()["agents"]["custom"]["sections"]
    written = path.read_bytes()
    assert migrate_global_instructions(constructed) is False
    assert path.read_bytes() == written

    for template in ("main", "subagent"):
        migrated["agents"][template]["sections"] = [
            section for section in migrated["agents"][template]["sections"]
            if section.get("name") != SECTION_NAME
        ]
    _write_json(path, migrated)
    removed = path.read_bytes()
    assert migrate_global_instructions(_prompt_manager(path)) is False
    assert path.read_bytes() == removed
    restored = json.loads(path.read_text(encoding="utf-8"))
    for template in ("main", "subagent"):
        assert all(section.get("name") != SECTION_NAME for section in restored["agents"][template]["sections"])


def test_migration_does_not_change_plugin_template(tmp_path, monkeypatch) -> None:
    _use_instructions_file(monkeypatch, tmp_path / "determinflow.md")
    base_path = tmp_path / "prompts.json"
    plugin_path = tmp_path / "plugin-prompts.json"
    base = _base_prompts()
    plugin = {"agents": {"demo-prompt": {"sections": [_section("intro", "plugin-owned", 1)]}}}
    _write_json(base_path, base)
    _write_json(plugin_path, plugin)
    plugin_bytes = plugin_path.read_bytes()
    store = LayeredJsonConfig(
        base_path,
        [OwnedPath("demo", plugin_path)],
        dict_sections=("agents",),
        resource_type="prompts",
    )
    manager = _prompt_manager(base_path, store)
    assert migrate_global_instructions(manager) is True
    assert plugin_path.read_bytes() == plugin_bytes
    saved = json.loads(base_path.read_text(encoding="utf-8"))
    assert "demo-prompt" not in saved["agents"]
    assert saved["migrations"] == [MIGRATION_ID]
    assert saved["agents"]["main"]["sections"][-1]["name"] == SECTION_NAME
    assert saved["agents"]["subagent"]["sections"][-1]["name"] == SECTION_NAME


def test_identity_hash_ignores_only_chat_only_global_instructions(tmp_path, monkeypatch) -> None:
    _use_instructions_file(monkeypatch, tmp_path / "missing-determinflow.md")
    definitions = {
        "main": _definition("main", "main"),
        "worker": _definition("worker", "subagent"),
    }
    monkeypatch.setattr(
        "src.agent.definition.get_agent_definition",
        lambda agent_type: definitions.get(agent_type),
    )
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: _Models())
    path = tmp_path / "prompts.json"
    _write_json(path, _base_prompts())
    manager = _prompt_manager(path)

    def digest(agent_type: str) -> str:
        definition = build_effective_agent_definition(agent_type, prompt_manager=manager)
        assert definition is not None
        return effective_agent_definition_sha256(definition)

    before = {agent_type: digest(agent_type) for agent_type in definitions}
    assert migrate_global_instructions(manager) is True
    assert {agent_type: digest(agent_type) for agent_type in definitions} == before

    assert manager.update_section(SECTION_NAME, {"chat_only": False}, agent_type="main") is True
    assert digest("main") != before["main"]
    assert digest("worker") == before["worker"]
    assert manager.update_section(SECTION_NAME, {"chat_only": True}, agent_type="main") is True
    assert digest("main") == before["main"]
    assert manager.update_section("chat_note", {"content": "另一段仅会话正文"}, agent_type="main") is True
    assert digest("main") != before["main"]


def test_legacy_settings_keys_still_load(tmp_path: Path) -> None:
    _write_json(tmp_path / "settings.json", {
        "roundtable": {
            "ROUNDTABLE_MAX_SEATS": 6,
            "ROUNDTABLE_MAX_ROUNDS": 10,
            "ROUNDTABLE_SEAT_MAX_TOOL_ROUNDS": 9,
            "ROUNDTABLE_DEFAULT_STRATEGY": "round_robin",
            "ROUNDTABLE_COMPRESSOR_ENABLED": "false",
            "ROUNDTABLE_COMPRESSOR_WINDOW": 20,
            "ROUNDTABLE_COMPRESSOR_INTERVAL": 3,
        },
        "system": {"MAX_CONTEXT_TOKENS": 1000000},
    })
    env = os.environ.copy()
    env["DETERMINFLOW_CONFIG_DIR"] = str(tmp_path)
    for key in (
        "MAX_TOOL_ROUNDS",
        "ROUNDTABLE_SEAT_MAX_TOOL_ROUNDS",
        "MAX_CONTEXT_TOKENS",
        "ROUNDTABLE_MAX_ROUNDS",
        "ROUNDTABLE_DEFAULT_STRATEGY",
        "ROUNDTABLE_COMPRESSOR_ENABLED",
        "ROUNDTABLE_COMPRESSOR_WINDOW",
        "ROUNDTABLE_COMPRESSOR_INTERVAL",
    ):
        env.pop(key, None)
    result = subprocess.run(
        [sys.executable, "-c", """
import json
from src import config
removed = [
    "ROUNDTABLE_MAX_ROUNDS",
    "ROUNDTABLE_DEFAULT_STRATEGY",
    "ROUNDTABLE_COMPRESSOR_ENABLED",
    "ROUNDTABLE_COMPRESSOR_WINDOW",
    "ROUNDTABLE_COMPRESSOR_INTERVAL",
]
print(json.dumps({
    "seat": config.ROUNDTABLE_SEAT_MAX_TOOL_ROUNDS,
    "tool_rounds": config.MAX_TOOL_ROUNDS,
    "context": config.MAX_CONTEXT_TOKENS,
    "removed_attrs": [key for key in removed if hasattr(config, key)],
    "listed": [key for key in removed + ["ROUNDTABLE_SEAT_MAX_TOOL_ROUNDS", "MAX_CONTEXT_TOKENS"] if any(item["key"] == key for item in config.CONFIG_ITEMS)],
}))
"""],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload == {
        "seat": 9,
        "tool_rounds": 9,
        "context": 1000000,
        "removed_attrs": [],
        "listed": [],
    }


def test_default_settings_keep_context_limit_and_drop_roundtable_keys() -> None:
    settings = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    assert set(settings["roundtable"]) == {"ROUNDTABLE_MAX_SEATS"}
    assert settings["system"]["MAX_CONTEXT_TOKENS"] == 1000000


def test_relaxed_limits_persist_in_the_same_groups(tmp_path, monkeypatch) -> None:
    import src.config as config

    settings = tmp_path / "settings.json"
    _write_json(settings, {})
    monkeypatch.setattr(config, "SETTINGS_CONFIG_FILE", settings)
    monkeypatch.setattr(config, "LANGGRAPH_RECURSION_LIMIT", config.LANGGRAPH_RECURSION_LIMIT)
    monkeypatch.setattr(config, "MAX_SUB_SESSIONS", config.MAX_SUB_SESSIONS)
    monkeypatch.setattr(config, "CODING_APPROVAL_TIMEOUT", config.CODING_APPROVAL_TIMEOUT)
    meta = {item["key"]: item for item in config.CONFIG_ITEMS}
    assert meta["LANGGRAPH_RECURSION_LIMIT"]["max"] == 1000
    assert meta["LANGGRAPH_RECURSION_LIMIT"]["group"] == "system"
    assert meta["MAX_SUB_SESSIONS"]["max"] == 200
    assert meta["MAX_SUB_SESSIONS"]["group"] == "agent"
    assert meta["CODING_APPROVAL_TIMEOUT"]["max"] == 3600
    assert meta["CODING_APPROVAL_TIMEOUT"]["group"] == "coding"
    for key, label in LABELS.items():
        assert meta[key]["label"] == label
    config.update_config({
        "LANGGRAPH_RECURSION_LIMIT": 1000,
        "MAX_SUB_SESSIONS": 200,
        "CODING_APPROVAL_TIMEOUT": 3600,
    }, persist=True)
    stored = json.loads(settings.read_text(encoding="utf-8"))
    assert stored["system"]["LANGGRAPH_RECURSION_LIMIT"] == 1000
    assert stored["agent"]["MAX_SUB_SESSIONS"] == 200
    assert stored["coding"]["CODING_APPROVAL_TIMEOUT"] == 3600
    assert config._load_settings()["LANGGRAPH_RECURSION_LIMIT"] == 1000
    assert config._load_settings()["MAX_SUB_SESSIONS"] == 200
    assert config._load_settings()["CODING_APPROVAL_TIMEOUT"] == 3600


def test_shell_environment_still_filters_read_keys(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ROUNDTABLE_SEAT_MAX_TOOL_ROUNDS", "9")
    monkeypatch.setenv("MAX_CONTEXT_TOKENS", "1000000")
    monkeypatch.setenv("ROUNDTABLE_MAX_ROUNDS", "10")
    home = str(tmp_path / "home")
    monkeypatch.setenv("HOME", home)
    env = shell_environment()
    assert "ROUNDTABLE_SEAT_MAX_TOOL_ROUNDS" not in env
    assert "MAX_CONTEXT_TOKENS" not in env
    assert env["ROUNDTABLE_MAX_ROUNDS"] == "10"
    assert env["HOME"] == home


def test_global_instruction_routes_return_the_documented_shape(tmp_path, monkeypatch) -> None:
    instructions = tmp_path / "determinflow.md"
    instructions.write_text("一行全局指令\n", encoding="utf-8")
    _use_instructions_file(monkeypatch, instructions)
    prompts = _base_prompts()
    prompts["agents"]["main"]["sections"].append(
        _section(SECTION_NAME, SECTION_CONTENT, 3, chat_only=True),
    )
    prompts["agents"]["demo-prompt"] = {"sections": [_section("intro", "owned", 0)]}
    path = tmp_path / "prompts.json"
    _write_json(path, prompts)
    plugin_path = tmp_path / "plugin.json"
    _write_json(plugin_path, {"agents": {"demo-prompt": prompts["agents"].pop("demo-prompt")}})
    _write_json(path, prompts)
    store = LayeredJsonConfig(
        path,
        [OwnedPath("demo", plugin_path)],
        dict_sections=("agents",),
        resource_type="prompts",
    )
    manager = _prompt_manager(path, store)
    agents = {
        "main": {"prompt_template": "main"},
        "worker": {"prompt_template": "subagent"},
        "plain": {},
        "writer": {"prompt_template": "custom"},
        "squeezer": {"prompt_template": "compressor"},
        "plugin-agent": {"prompt_template": "demo-prompt"},
    }
    response = _client(manager, agents).get("/api/settings/global-instructions")
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"path", "content", "tokens", "variable", "references"}
    assert body["path"].endswith("determinflow.md")
    assert Path(body["path"]).is_absolute()
    assert body["content"] == "一行全局指令\n"
    assert body["tokens"] == count_text(body["content"])
    assert body["variable"] == "determinflow_md"
    assert body["references"] == [
        {
            "prompt_type": "main",
            "agents": ["main"],
            "editable": True,
            "referenced": True,
            "chat_only": True,
        },
        {
            "prompt_type": "subagent",
            "agents": ["worker", "plain"],
            "editable": True,
            "referenced": False,
            "chat_only": None,
        },
        {
            "prompt_type": "custom",
            "agents": ["writer"],
            "editable": True,
            "referenced": False,
            "chat_only": None,
        },
        {
            "prompt_type": "demo-prompt",
            "agents": ["plugin-agent"],
            "editable": False,
            "referenced": False,
            "chat_only": None,
        },
    ]
    assert all(item["prompt_type"] not in {"compressor", "cli_adapter", "unused"} for item in body["references"])


def test_global_instructions_over_limit_returns_400(tmp_path, monkeypatch) -> None:
    instructions = tmp_path / "determinflow.md"
    instructions.write_text("原始", encoding="utf-8")
    _use_instructions_file(monkeypatch, instructions)
    path = tmp_path / "prompts.json"
    _write_json(path, _base_prompts())
    client = _client(_prompt_manager(path), {"main": {"prompt_template": "main"}})
    rejected = client.put(
        "/api/settings/global-instructions",
        json={"content": "x" * (CONTENT_LIMIT + 1)},
    )
    assert rejected.status_code == 400
    assert instructions.read_text(encoding="utf-8") == "原始"
    accepted = client.put(
        "/api/settings/global-instructions",
        json={"content": "y" * CONTENT_LIMIT},
    )
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["content"] == "y" * CONTENT_LIMIT
    assert accepted.json()["tokens"] == count_text("y" * CONTENT_LIMIT)
    assert instructions.read_text(encoding="utf-8") == "y" * CONTENT_LIMIT


def test_add_reference_to_custom_template(tmp_path, monkeypatch) -> None:
    _use_instructions_file(monkeypatch, tmp_path / "determinflow.md")
    path = tmp_path / "prompts.json"
    _write_json(path, _base_prompts())
    client = _client(_prompt_manager(path), {"writer": {"prompt_template": "custom"}})
    created = client.post(
        "/api/settings/global-instructions/references",
        json={"prompt_type": "custom"},
    )
    assert created.status_code == 200, created.text
    reference = next(item for item in created.json()["references"] if item["prompt_type"] == "custom")
    assert reference == {
        "prompt_type": "custom",
        "agents": ["writer"],
        "editable": True,
        "referenced": True,
        "chat_only": True,
    }
    saved = json.loads(path.read_text(encoding="utf-8"))
    sections = saved["agents"]["custom"]["sections"]
    assert sections[0]["order"] == 3
    assert sections[-1]["name"] == SECTION_NAME
    assert sections[-1]["content"] == SECTION_CONTENT
    assert sections[-1]["order"] == 4
    assert sections[-1]["chat_only"] is True
    again = client.post(
        "/api/settings/global-instructions/references",
        json={"prompt_type": "custom"},
    )
    assert again.status_code == 200
    repeated = json.loads(path.read_text(encoding="utf-8"))["agents"]["custom"]["sections"]
    assert [section["name"] for section in repeated] == [section["name"] for section in sections]


def test_add_reference_to_plugin_template_returns_403(tmp_path, monkeypatch) -> None:
    _use_instructions_file(monkeypatch, tmp_path / "determinflow.md")
    base_path = tmp_path / "prompts.json"
    plugin_path = tmp_path / "plugin.json"
    _write_json(base_path, _base_prompts())
    plugin = {"agents": {"demo-prompt": {"sections": [
        _section("intro", "plugin-owned", 1),
        _section(SECTION_NAME, SECTION_CONTENT, 2, chat_only=True),
    ]}}}
    _write_json(plugin_path, plugin)
    plugin_bytes = plugin_path.read_bytes()
    store = LayeredJsonConfig(
        base_path,
        [OwnedPath("demo", plugin_path)],
        dict_sections=("agents",),
        resource_type="prompts",
    )
    client = _client(
        _prompt_manager(base_path, store),
        {"plugin-agent": {"prompt_template": "demo-prompt"}},
    )
    response = client.post(
        "/api/settings/global-instructions/references",
        json={"prompt_type": "demo-prompt"},
    )
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "extension_resource_read_only"
    assert plugin_path.read_bytes() == plugin_bytes


def test_same_name_without_variable_returns_409(tmp_path, monkeypatch) -> None:
    _use_instructions_file(monkeypatch, tmp_path / "determinflow.md")
    prompts = _base_prompts()
    prompts["agents"]["custom"]["sections"].append(
        _section(SECTION_NAME, "用户自己写的分段", 7, enabled=False),
    )
    path = tmp_path / "prompts.json"
    _write_json(path, prompts)
    client = _client(_prompt_manager(path), {"writer": {"prompt_template": "custom"}})
    response = client.post(
        "/api/settings/global-instructions/references",
        json={"prompt_type": "custom"},
    )
    assert response.status_code == 409
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["agents"]["custom"]["sections"][-1]["content"] == "用户自己写的分段"
    missing = client.post(
        "/api/settings/global-instructions/references",
        json={"prompt_type": "missing-template"},
    )
    assert missing.status_code == 404


def test_settings_sections_catalog() -> None:
    sections = list_settings_sections()
    assert [
        (section["id"], section["title"], section["order"]) for section in sections
    ] == list(CATALOG)
    client = TestClient(
        _client_app(),
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 50000),
    )
    response = client.get("/api/settings/sections")
    assert response.status_code == 200
    core = [item for item in response.json()["sections"] if item["kind"] == "core"]
    assert [(item["id"], item["title"], item["order"]) for item in core] == list(CATALOG)
    ids = {item["id"] for item in response.json()["sections"]}
    for removed in REMOVED_SECTION_IDS:
        assert removed not in ids


def _client_app() -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    app.state.extension_manager = SimpleNamespace(plugin_management=None)
    return app


def test_settings_about(tmp_path, monkeypatch) -> None:
    clear_about_commit_cache()
    monkeypatch.setenv("DETERMINFLOW_APP_VERSION", "9.9.9")
    monkeypatch.setenv("DETERMINFLOW_BUILD_COMMIT", "abc1234extra")
    client = TestClient(_client_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 50000))
    response = client.get("/api/settings/about")
    assert response.status_code == 200
    assert response.json() == {"version": "9.9.9", "commit": "abc1234extra"}

    monkeypatch.delenv("DETERMINFLOW_APP_VERSION", raising=False)
    monkeypatch.delenv("DETERMINFLOW_BUILD_COMMIT", raising=False)
    clear_about_commit_cache()
    with (REPO_ROOT / "pyproject.toml").open("rb") as handle:
        declared_version = str(tomllib.load(handle)["project"]["version"]).strip()
    assert declared_version
    assert about_payload()["version"] == declared_version
    clear_about_commit_cache()
    calls = {"count": 0}

    def read_once(root: Path) -> str:
        calls["count"] += 1
        return "0123456789ab"

    monkeypatch.setattr("src.settings.about._read_head_commit", read_once)
    assert about_commit() == "0123456789ab"
    assert about_commit() == "0123456789ab"
    assert calls["count"] == 1

    monkeypatch.setattr("src.config.BASE_DIR", tmp_path)
    assert about_payload()["version"] == "unknown"
    (tmp_path / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    assert about_payload()["version"] == "unknown"
    clear_about_commit_cache()
    monkeypatch.setattr("src.settings.about._read_head_commit", lambda root: None)
    assert about_commit() is None
    clear_about_commit_cache()


def test_startup_migration_is_outside_prompt_manager_constructor() -> None:
    from src.web_server import lifespan

    init_source = inspect.getsource(PromptManager.__init__)
    lifespan_source = inspect.getsource(lifespan)
    assert "migrate_global_instructions" not in init_source
    assert "if not is_workflow_executor:" in lifespan_source
    assert "migrate_global_instructions(prompt_mgr)" in lifespan_source


def test_about_commit_reads_worktree_head(monkeypatch) -> None:
    monkeypatch.delenv("DETERMINFLOW_BUILD_COMMIT", raising=False)
    clear_about_commit_cache()
    expected = subprocess.check_output(
        ["git", "rev-parse", "--short=12", "HEAD"],
        cwd=REPO_ROOT,
        text=True,
        timeout=30,
    ).strip()
    assert about_commit() == expected
    clear_about_commit_cache()
