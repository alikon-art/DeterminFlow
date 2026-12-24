"""工具桥按组放行（设计文档 4.3 / 5.2）。

给 CLI 的工具清单 = 该 Agent 原本能用的工具，减去"CLI 自带"的编码组，以及
跨进程不该有的 Workflow 节点专用、删除会话、修改系统提示等工具。
参数 Schema 一字不改，描述只加前缀。
"""
from __future__ import annotations

from typing import Any, Iterable

from src.agent.session_scope import is_interactive_main
from src.tools.terminal_tools import TERMINAL_TOOL_NAMES

MCP_SERVER_NAME = "determinflow"
BRIDGE_DESCRIPTION_PREFIX = "来自 DeterminFlow 的工具："

# CLI 自带，不桥接。
CLI_OWNED_GROUPS = frozenset({"coding"})

# 跨进程不该有：Workflow 节点专用、删除会话、修改系统提示与运行参数、资源写操作。
NOT_BRIDGED_TOOLS = frozenset({
    "complete_node_task",
    "reject_upstream",
    "delete_session",
    "update_system_prompt",
    "set_temperature",
    "skill_manage",
    "skill_group_manage",
    "rule_manage",
    "rule_group_manage",
    "cronjob",
}) | TERMINAL_TOOL_NAMES


def _group_of(tool_name: str, registry: Any | None) -> str | None:
    if registry is None:
        from src.tools.coding_tools import CODING_TOOL_NAMES
        return "coding" if tool_name in CODING_TOOL_NAMES else None
    return registry.get_tool_group_id(tool_name)


def bridged_tools(
    tools: Iterable[Any],
    registry: Any | None = None,
    session: Any | None = None,
) -> list[Any]:
    """按会话已解析的工具列表过滤出可经桥透传的工具（保持原顺序）。"""
    allow_ask_user = session is not None and is_interactive_main(session)
    result = []
    for tool in tools:
        name = getattr(tool, "name", "")
        if not name or name in NOT_BRIDGED_TOOLS:
            continue
        if name == "ask_user" and allow_ask_user:
            result.append(tool)
            continue
        if _group_of(name, registry) in CLI_OWNED_GROUPS:
            continue
        result.append(tool)
    return result


def tool_input_schema(tool: Any) -> dict:
    schema_model = tool.get_input_schema() if hasattr(tool, "get_input_schema") else None
    if schema_model is None:
        return {"type": "object", "properties": {}}
    if hasattr(schema_model, "model_json_schema"):
        schema = schema_model.model_json_schema()
    elif hasattr(schema_model, "schema"):
        schema = schema_model.schema()
    else:
        schema = {}
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    return schema


def describe_bridged_tool(tool: Any) -> dict:
    return {
        "name": tool.name,
        "description": f"{BRIDGE_DESCRIPTION_PREFIX}{tool.description or ''}",
        "input_schema": tool_input_schema(tool),
    }


def tool_prompt_lines(tools: Iterable[Any]) -> str:
    lines = []
    for tool in tools:
        description = (tool.description or "").strip().splitlines()
        first = description[0].strip() if description else ""
        lines.append(f"- {tool.name}：{first}" if first else f"- {tool.name}")
    return "\n".join(lines)
