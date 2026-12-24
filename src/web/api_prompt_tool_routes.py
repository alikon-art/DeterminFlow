"""提示词、系统状态、工具和智能体可见性路由，从 api_routes 原样搬出。"""

import logging

from fastapi import HTTPException, Request
from pydantic import BaseModel

from src.agent import turn_activity
from src.prompts.manager import TemplateInUseError
from src.prompts.sections import displayed_section_order, section_sort_order
from src.web.event_bus import event_bus
from src.web.resource_metadata import prompt_access, prompt_template_list, with_resource_access

from .api_route_support import (
    _get_agent_config_manager,
    _get_mcp_client,
    _get_prompt_manager,
    _get_prompt_manager_by_type,
    _get_session_manager,
)

from .api_router import router

logger = logging.getLogger("src.web.api_routes")

# ============ 提示词 API ============



@router.get("/prompt")

async def get_prompt(request: Request):

    """获取当前系统提示词"""

    pm = _get_prompt_manager(request)

    return {**pm.get_prompt(), **prompt_access(pm, "main")}





@router.get("/prompt/history")

async def get_prompt_history(request: Request):

    """获取提示词修改历史"""

    pm = _get_prompt_manager(request)

    return {"history": pm.get_history()}


@router.get("/prompt-templates")
async def get_prompt_templates(request: Request):
    """获取所有可用的提示词模板名称列表（从 prompts_config.json 动态读取）。"""
    pm = _get_prompt_manager(request)
    return prompt_template_list(pm)


@router.delete("/prompt-templates/{template_name}")
async def delete_prompt_template(template_name: str, request: Request):
    """删除指定的提示词模板。"""
    pm = _get_prompt_manager(request)
    acm = _get_agent_config_manager(request)
    if acm is None:
        raise HTTPException(status_code=500, detail="Agent 配置管理器未初始化")
    try:
        success = pm.delete_agent_type(template_name, agent_configs=acm.get_all_agents())
        if not success:
            return {"success": False, "message": f"模板 '{template_name}' 不存在"}
        return {"success": True, "message": f"模板 '{template_name}' 已删除"}
    except TemplateInUseError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except ValueError as e:
        return {"success": False, "message": str(e)}


@router.get("/prompt-sections")

async def get_prompt_sections(request: Request, include_content: bool = False, prompt_type: str = "main"):

    """

    获取各提示词 section 的名称、token 估算和缓存状态（可观测性接口）。



    体现 Claude Code 提示词工程法则 11（可观测性是一级公民）：

    如果你不能观测 prompt，你就不能优化 prompt。



    Query params:

        include_content: 是否在响应中包含各 section 的完整内容（默认 False）



    返回格式：

    {

        "sections": [

            {

                "name": "intro",

                "token_estimate": 30,

                "cache_break": false,

                "cache_break_reason": "",

                "content_preview": "你是一个能够深度理解用户思维..."

                // 仅当 include_content=true 时包含：

                // "content": "完整内容..."

            }

        ],

        "total_token_estimate": 450,

        "sections_count": 8,

        "priority_in_use": "default_sections"

    }

    """

    pm = _get_prompt_manager_by_type(request, prompt_type)

    # 从统一 PromptManager 获取指定模板的 sections
    # 注意：不按 enabled 过滤，返回所有 sections（含 disabled），
    # 由前端负责在编辑器展示所有、在预览中仅展示 enabled 的。
    from src.core.token_count import count_text
    raw_sections = pm.get_sections(prompt_type)
    sorted_sections = sorted(raw_sections, key=lambda s: section_sort_order(s, 0))

    if not include_content:
        sections = [
            {
                "name": s.get("name", ""),
                "token_estimate": count_text(s.get("content", "")),
                "cache_break": s.get("cache_break", False),
                "cache_break_reason": s.get("cache_break_reason", ""),
                "enabled": s.get("enabled", True),
                "workflow_only": s.get("workflow_only", False),
                "chat_only": s.get("chat_only", False),
                "content_preview": s.get("content", "")[:80],
            }
            for s in sorted_sections
        ]
    else:
        sections = [
            {
                "name": s.get("name", ""),
                "content": s.get("content", ""),
                "token_estimate": count_text(s.get("content", "")),
                "cache_break": s.get("cache_break", False),
                "cache_break_reason": s.get("cache_break_reason", ""),
                "enabled": s.get("enabled", True),
                "workflow_only": s.get("workflow_only", False),
                "chat_only": s.get("chat_only", False),
                "order": displayed_section_order(s, i),
            }
            for i, s in enumerate(sorted_sections)
        ]

    return {
        "sections": sections,
        "total_token_estimate": sum(count_text(s.get("content", "")) for s in sorted_sections),
        "sections_count": len(sections),
        "priority_in_use": f"{prompt_type}_sections",
        "prompt_version": pm.get_version(prompt_type), **prompt_access(pm, prompt_type),
    }





# ============ 系统状态 API ============



@router.get("/system/status")

async def get_system_status(request: Request):

    """获取系统全局状态"""

    sm = _get_session_manager(request)

    pm = _get_prompt_manager(request)

    mcp = _get_mcp_client(request)



    prompt_data = pm.get_prompt()

    bus_stats = event_bus.get_stats()
    workflow_manager = getattr(request.app.state, "workflow_manager", None)
    execution_control = (
        workflow_manager.get_execution_control()
        if workflow_manager is not None
        else None
    )
    from src.workflow.executor_observability import collect_workflow_executor_status
    workflow_executor = await collect_workflow_executor_status(
        getattr(request.app.state, "workflow_executor_pool", None),
    )



    # 获取 temperature（从 ModelManager 动态获取）
    temperature = None
    try:
        from src.core.model_manager import get_model_manager
        model_manager = get_model_manager()
        default_model = model_manager.get_default_model()
        provider_id = default_model.split(":", 1)[0] if default_model else ""
        provider_config = model_manager.get_provider(provider_id) or {}
        hyperparams = provider_config.get("hyperparameter_values", {})
        temperature = hyperparams.get("temperature", 1.0)
    except Exception as e:
        logger.warning(f"获取 temperature 失败: {e}")

    main_sessions = sm.get_main_session_summaries()

    return {
        "main_session": None,
        "main_sessions": main_sessions,
        "active_sub_count": sm.get_active_sub_count(),
        "total_sessions": sm.get_total_session_count(),
        "prompt_version": prompt_data.get("version", 0),
        "prompt_last_modified": prompt_data.get("last_modified", ""),
        "temperature": temperature,
        "mcp_connected": len(mcp.connections) > 0,
        "mcp_servers": list(mcp.connections.keys()),
        "mcp_tools_count": len(mcp.get_tools()),
        "event_bus_stats": bus_stats,
        "execution_control": execution_control,
        "assistant_activity": turn_activity.snapshot(),
        "workflow_executor": workflow_executor,
    }





@router.get("/tools")
async def list_tools(request: Request):
    """获取所有已注册工具列表及分组定义"""
    registry = request.app.state.tool_registry
    all_tools = registry.get_tools()
    return {
        "tools": all_tools,
        "groups": registry.get_groups(),
        "total": len(all_tools),
    }


# ============ Tool Groups CRUD API ============

class CreateToolGroupRequest(BaseModel):
    id: str
    name: str
    description: str = ""


class UpdateToolGroupRequest(BaseModel):
    name: str | None = None
    description: str | None = None


@router.post("/tools/groups")
async def create_tool_group(body: CreateToolGroupRequest, request: Request):
    """创建新工具分组"""
    registry = request.app.state.tool_registry
    group = registry.add_group(body.id, body.name, body.description)
    if not group:
        raise HTTPException(status_code=400, detail=f"工具分组 '{body.id}' 已存在或创建失败")
    return {"success": True, "group": group}


@router.put("/tools/groups/{group_id}")
async def update_tool_group(group_id: str, body: UpdateToolGroupRequest, request: Request):
    """更新工具分组名称/描述"""
    registry = request.app.state.tool_registry
    updates = {k: v for k, v in body.model_dump().items() if v is not None}
    success = registry.update_group(group_id, updates)
    if not success:
        raise HTTPException(status_code=404, detail=f"工具分组 '{group_id}' 不存在")
    return {"success": True}


@router.delete("/tools/groups/{group_id}")
async def delete_tool_group(group_id: str, request: Request):
    """删除工具分组（需保证组内无工具）"""
    registry = request.app.state.tool_registry
    success, msg = registry.delete_group(group_id)
    if not success:
        raise HTTPException(status_code=400, detail=msg)
    return {"success": True, "message": f"工具分组 '{group_id}' 已删除"}





@router.get("/agent-definitions")
async def list_agent_definitions(request: Request):
    """获取所有已注册的 Agent 类型定义"""
    from src.agent.definition import list_agent_types
    return {"agent_types": with_resource_access(list_agent_types(), _get_agent_config_manager(request), "agents", "agents", "agent_type")}


@router.get("/agent-types")
async def get_agent_types(request: Request):
    """获取所有 Agent 类型列表（用于下拉选择），含 available_for_sub_session 过滤字段"""
    from src.agent.definition import list_agent_types
    types = [{"agent_type": t["agent_type"], "description": t["description"],
              "available_for_sub_session": t.get("available_for_sub_session", True)}
             for t in list_agent_types()]
    return {"agent_types": with_resource_access(types, _get_agent_config_manager(request), "agents", "agents", "agent_type")}


class UpdateAgentVisibilityRequest(BaseModel):
    visible_skill_group_ids: list[str] | None = None
    visible_rule_group_ids: list[str] | None = None


@router.put("/agent-definitions/{agent_type}/visibility")
async def update_agent_visibility(agent_type: str, body: UpdateAgentVisibilityRequest, request: Request):
    """更新 Agent 的可见性配置（可见的 skill 组和 rule 组）"""
    from src.agent.config_manager import AgentConfigManager
    acm: AgentConfigManager | None = getattr(request.app.state, "agent_config_manager", None)
    if not acm:
        raise HTTPException(status_code=500, detail="Agent 配置管理器未初始化")
    acm.assert_writable("agents", agent_type, body.model_dump(exclude_unset=True))
    updates = {}
    if body.visible_skill_group_ids is not None:
        updates["visible_skill_group_ids"] = body.visible_skill_group_ids
    if body.visible_rule_group_ids is not None:
        updates["visible_rule_group_ids"] = body.visible_rule_group_ids
    
    if not updates:
        raise HTTPException(status_code=400, detail="未提供更新字段")
    
    success = acm.update_agent(agent_type, updates)
    if not success:
        raise HTTPException(status_code=500, detail="更新可见性配置失败")
    
    return {"success": True, "agent_type": agent_type, **updates}



