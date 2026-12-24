"""智能体定义路由，从 api_routes 原样搬出。"""

import logging

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, SkipValidation, ValidationError

from src.prompts.manager import BUILTIN_PROMPT_TEMPLATES
from src.resources.policy import ResourceReadOnlyError
from src.web.resource_metadata import agent_config_with_access

from .api_route_support import _get_agent_config_manager, _get_prompt_manager

from .api_router import router

logger = logging.getLogger("src.web.api_routes")

# ============ Agent 定义配置 API ============

class UpdateAgentRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    description: str | None = None
    tools: list[str] | None = None
    disallowed_tools: list[str] | None = None
    model: str | None = None
    max_turns: int | None = None
    system_prompt_template: str | None = None
    copy_main_workspace: bool | None = None
    extension_options: dict[str, dict] | None = None
    visible_skill_group_ids: list[str] | None = None
    visible_rule_group_ids: list[str] | None = None
    model_params: dict | None = None
    prompt_template: SkipValidation[str | None] = None


class PromptSectionDraft(BaseModel):
    name: str = Field(min_length=1)
    content: str
    enabled: bool = True
    order: int
    workflow_only: bool = False
    chat_only: bool = False
    cache_break: bool = False
    cache_break_reason: str = ""


class TemplateVariableDraft(BaseModel):
    key: str
    name: str
    description: str = ""
    default: str = ""
    required: bool = False


class AgentPromptDraft(BaseModel):
    copy_from: str = "subagent"
    sections: list[PromptSectionDraft] | None = None
    template_variables: list[TemplateVariableDraft] | None = None


class AddAgentRequest(BaseModel):
    # Validate these fields after plugin write checks to preserve the 403/400 order.
    agent_type: SkipValidation[str]
    description: str = ""
    tools: list[str] | None = None
    disallowed_tools: list[str] | None = None
    model: str | None = None
    max_turns: int = 10
    system_prompt_template: str = ""
    copy_main_workspace: bool | None = None
    extension_options: dict[str, dict] | None = None
    model_params: dict | None = None
    prompt_template: SkipValidation[str] = "subagent"
    visible_skill_group_ids: list[str] | None = None
    visible_rule_group_ids: list[str] | None = None
    prompt: SkipValidation[AgentPromptDraft | None] = None


def _validate_new_agent_name(name: object) -> None:
    import re

    if (not isinstance(name, str) or name == "user_injection"
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name)):
        raise HTTPException(status_code=400, detail="智能体或提示词名称不合法")


def _validate_prompt_binding(request: Request, template: object) -> None:
    if not isinstance(template, str) or template not in _get_prompt_manager(request).list_agent_types():
        raise HTTPException(status_code=400, detail=f"提示词模板不存在: {template!r}")


def _compensate_agent_creation(acm, pm, agent_type: str) -> None:
    try:
        if not acm.reload():
            logger.warning("无法确认智能体 %s 是否已写入，保留提示词", agent_type)
        elif acm.get_agent_config(agent_type) is None:
            pm.delete_agent_type(agent_type, agent_configs=acm.get_all_agents())
    except Exception:
        logger.exception("清理创建失败的智能体提示词失败: %s", agent_type)


@router.get("/agent-definitions/config")
async def get_agent_definitions_config(request: Request):
    """获取 agent 定义配置"""
    acm = _get_agent_config_manager(request)
    if not acm:
        raise HTTPException(status_code=500, detail="Agent 配置管理器未初始化")
    
    return {
        "config": agent_config_with_access(acm),
        "has_config": acm.has_config(),
    }


@router.put("/agent-definitions/{agent_type}")
async def update_agent_definition(agent_type: str, body: UpdateAgentRequest, request: Request):
    """更新 agent 定义"""
    acm = _get_agent_config_manager(request)
    if not acm:
        raise HTTPException(status_code=500, detail="Agent 配置管理器未初始化")
    
    # 使用 exclude_unset=True 只获取前端实际发送的字段
    # 这样可以正确处理 copy_main_workspace=null 的情况
    updates = body.model_dump(exclude_unset=True, warnings=False)
    acm.assert_writable("agents", agent_type, updates)
    updates = {key: value for key, value in updates.items() if key in UpdateAgentRequest.model_fields}
    existing = acm.get_agent_config(agent_type)
    if existing is None:
        _validate_new_agent_name(agent_type)
    if "prompt_template" in updates and (
        existing is None or updates["prompt_template"] != existing.get("prompt_template", "subagent")
    ):
        _validate_prompt_binding(request, updates["prompt_template"])
    success = acm.update_agent(agent_type, updates)
    
    if not success:
        raise HTTPException(status_code=400, detail=f"更新 agent {agent_type} 失败")
    
    return {"success": True, "message": f"Agent {agent_type} 已更新"}


@router.post("/agent-definitions")
async def add_agent_definition(body: AddAgentRequest, request: Request):
    """添加新 agent 定义"""
    acm = _get_agent_config_manager(request)
    if not acm:
        raise HTTPException(status_code=500, detail="Agent 配置管理器未初始化")
    
    agent_type = body.agent_type
    definition = body.model_dump(exclude={"agent_type", "prompt", "prompt_template"})
    pm = None
    if isinstance(agent_type, str):
        acm.assert_writable("agents", agent_type, definition, operation="create")
        if body.prompt is not None:
            pm = _get_prompt_manager(request)
            pm.assert_writable("agents", agent_type, operation="create")
            if agent_type in BUILTIN_PROMPT_TEMPLATES:
                raise HTTPException(status_code=400, detail=f"不能创建同名内置模板: {agent_type}")
    _validate_new_agent_name(agent_type)
    if pm is not None:
        try:
            draft = AgentPromptDraft.model_validate(body.prompt, strict=True)
        except ValidationError as exc:
            raise HTTPException(status_code=400, detail=f"提示词草稿不合法: {exc.error_count()} 个字段错误") from exc
        if draft.sections is not None and len({section.name for section in draft.sections}) != len(draft.sections):
            raise HTTPException(status_code=400, detail="提示词分段名称不能重复")
        definition["prompt_template"] = agent_type
    else:
        if "prompt_template" in body.model_fields_set:
            _validate_prompt_binding(request, body.prompt_template)
        definition["prompt_template"] = body.prompt_template

    if acm.get_agent_config(agent_type) is not None:
        raise HTTPException(status_code=409, detail=f"智能体已存在: {agent_type}")
    if pm is not None:
        data = draft.model_dump()
        try:
            pm.copy_template(
                agent_type, data["copy_from"],
                sections=data["sections"], template_variables=data["template_variables"],
            )
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=f"提示词模板已存在: {agent_type}") from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"来源提示词模板不存在: {draft.copy_from}") from exc

    try:
        if not acm.add_agent(agent_type, definition):
            raise HTTPException(status_code=400, detail=f"添加 agent {agent_type} 失败")
    except Exception:
        if pm is not None:
            _compensate_agent_creation(acm, pm, agent_type)
        raise
    
    return {"success": True, "message": f"已添加 agent {agent_type}"}


@router.delete("/agent-definitions/{agent_type}")
async def delete_agent_definition(agent_type: str, request: Request):
    """删除 agent 定义（仅删除配置，内置定义不受影响）"""
    acm = _get_agent_config_manager(request)
    if not acm:
        raise HTTPException(status_code=500, detail="Agent 配置管理器未初始化")
    
    acm.assert_writable("agents", agent_type, operation="delete")
    definition = acm.get_agent_config(agent_type)
    success = acm.delete_agent(agent_type)
    
    if not success:
        raise HTTPException(status_code=404, detail=f"Agent {agent_type} 不存在于配置中")
    
    prompt_deleted = False
    if definition is not None and definition.get("prompt_template") == agent_type:
        try:
            pm = _get_prompt_manager(request)
            prompt_deleted = pm.delete_agent_type(agent_type, agent_configs=acm.get_all_agents())
        except (ResourceReadOnlyError, ValueError) as exc:
            logger.warning("保留智能体 %s 的提示词: %s", agent_type, exc)
        except Exception:
            logger.exception("删除智能体 %s 的提示词失败", agent_type)
    return {"success": True, "message": f"已删除 agent {agent_type} 的配置", "prompt_deleted": prompt_deleted}


@router.post("/agent-definitions/reload")
async def reload_agent_definitions(request: Request):
    """重新加载 agent 定义配置"""
    acm = _get_agent_config_manager(request)
    if not acm:
        raise HTTPException(status_code=500, detail="Agent 配置管理器未初始化")
    
    acm.reload()
    
    return {"success": True, "message": "Agent 定义配置已重新加载"}
