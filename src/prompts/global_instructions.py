"""全局指令文件 determinflow.md 的读取、保存、引用和一次性迁移。

迁移只由主服务启动时显式调用。PromptManager 的构造函数不调用它，
临时实例和执行器进程因此不会改写提示词配置。
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

from src.core.token_count import count_text
from src.resources.policy import ResourceReadOnlyError

logger = logging.getLogger(__name__)

MIGRATION_ID = "global_instructions_v1"
VARIABLE_NAME = "determinflow_md"
SECTION_NAME = "global_instructions"
SECTION_CONTENT = "## 全局指令\n\n{{determinflow_md}}"
PLACEHOLDER = "{{" + VARIABLE_NAME + "}}"
CONTENT_LIMIT = 100_000
EXCLUDED_TEMPLATES = frozenset({"compressor", "cli_adapter"})
MIGRATION_TEMPLATES = ("main", "subagent")


def global_instructions_path() -> Path:
    """配置目录下的 determinflow.md。文件可以尚不存在。"""
    from src.config import CONFIG_DIR

    return Path(CONFIG_DIR) / "determinflow.md"


def read_global_instructions_text() -> str:
    """每次直接读文件。不存在、为空或读失败时返回空字符串。"""
    path = global_instructions_path()
    try:
        if not path.is_file():
            return ""
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        logger.warning("无法读取全局指令文件: %s", path, exc_info=True)
        return ""


def write_global_instructions_text(content: str) -> None:
    """原子替换 determinflow.md。超过 100000 字符时拒绝写入。"""
    if not isinstance(content, str):
        raise TypeError("全局指令内容必须是字符串")
    if len(content) > CONTENT_LIMIT:
        raise ValueError("全局指令超过 100000 字符")
    path = global_instructions_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".determinflow.", suffix=".tmp", dir=path.parent)
    temp_path = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def default_section(order: int) -> dict:
    """追加到模板末尾的默认分段。仅会话，避免进入工作流渲染。"""
    return {
        "name": SECTION_NAME,
        "content": SECTION_CONTENT,
        "token_estimate": count_text(SECTION_CONTENT),
        "cache_break": False,
        "cache_break_reason": "",
        "enabled": True,
        "workflow_only": False,
        "chat_only": True,
        "order": order,
    }


def next_section_order(sections: list) -> int:
    """现有整数 order 的最大值加 1。没有整数 order 时用 0。"""
    orders: list[int] = []
    for section in sections:
        if not isinstance(section, dict):
            continue
        order = section.get("order")
        if isinstance(order, bool) or not isinstance(order, int):
            continue
        orders.append(order)
    if not orders:
        return 0
    return max(orders) + 1


def section_contains_variable(section: dict) -> bool:
    return PLACEHOLDER in str(section.get("content") or "")


def template_already_has_instruction(sections: list) -> bool:
    """同名分段或正文已经写出变量时，不再插入第二个分段。"""
    for section in sections:
        if not isinstance(section, dict):
            continue
        if section.get("name") == SECTION_NAME or section_contains_variable(section):
            return True
    return False


def enabled_variable_sections(sections: list[dict]) -> list[dict]:
    return [
        section
        for section in sections
        if section.get("enabled", True) and section_contains_variable(section)
    ]


def _agent_templates(agent_configs: dict) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for agent_type, definition in agent_configs.items():
        if isinstance(definition, dict):
            template = definition.get("prompt_template") or "subagent"
        else:
            template = "subagent"
        grouped.setdefault(str(template), []).append(str(agent_type))
    return grouped


def build_global_instructions_payload(manager, agent_configs: dict | None) -> dict:
    """三个全局指令接口共用的返回体。"""
    content = read_global_instructions_text()
    templates = _agent_templates(agent_configs or {})
    config = manager.get_config()
    owners = manager.owners("agents")
    references: list[dict] = []
    for name in config.get("agents", {}):
        if name in EXCLUDED_TEMPLATES:
            continue
        agents = templates.get(name, [])
        if not agents:
            continue
        matched = enabled_variable_sections(manager.get_sections(name))
        referenced = bool(matched)
        references.append({
            "prompt_type": name,
            "agents": agents,
            "editable": name not in owners,
            "referenced": referenced,
            "chat_only": matched[0].get("chat_only", False) if referenced else None,
        })
    path = global_instructions_path()
    return {
        "path": str(path if path.is_absolute() else path.resolve()),
        "content": content,
        "tokens": count_text(content),
        "variable": VARIABLE_NAME,
        "references": references,
    }


def add_global_instructions_reference(manager, prompt_type: str) -> None:
    """给指定模板追加默认分段。已有启用引用时不改文件。"""
    config = manager.get_config()
    agents = config.get("agents", {})
    if prompt_type not in agents:
        raise KeyError(prompt_type)
    owner = manager.owners("agents").get(prompt_type)
    if owner:
        raise ResourceReadOnlyError(
            "prompts", "agents", prompt_type, owner, ["sections"], "update",
        )
    if enabled_variable_sections(manager.get_sections(prompt_type)):
        return
    template = agents[prompt_type]
    raw_sections = template.get("sections") if isinstance(template, dict) else None
    if not isinstance(raw_sections, list):
        raw_sections = []
    if any(isinstance(section, dict) and section.get("name") == SECTION_NAME for section in raw_sections):
        raise FileExistsError(prompt_type)
    added = manager.add_section(default_section(next_section_order(raw_sections)), prompt_type)
    if not added:
        raise FileExistsError(prompt_type)


def migrate_global_instructions(manager) -> bool:
    """给基础配置的 main、subagent 追加默认分段，并写下迁移标记。

    已有标记时直接返回，不写文件。插件拥有的模板不修改。
    返回 True 表示这次写过配置文件。
    """
    config = manager.get_config()
    migrations = config.get("migrations")
    recorded = list(migrations) if isinstance(migrations, list) else []
    if MIGRATION_ID in recorded:
        return False

    owners = manager.owners("agents")
    agents = config.get("agents")
    if not isinstance(agents, dict):
        agents = {}
        config["agents"] = agents
    inserted_main = False
    for name in MIGRATION_TEMPLATES:
        if owners.get(name):
            continue
        template = agents.get(name)
        if not isinstance(template, dict):
            continue
        sections = template.get("sections")
        if not isinstance(sections, list):
            sections = []
            template["sections"] = sections
        if template_already_has_instruction(sections):
            continue
        sections.append(default_section(next_section_order(sections)))
        if name == "main":
            inserted_main = True

    config["migrations"] = [*recorded, MIGRATION_ID]
    manager._write_config(config)
    if inserted_main:
        manager._rebuild_cache("main")
    logger.info("提示词配置已写入 %s 迁移标记", MIGRATION_ID)
    return True
