"""Rule 和提示词 section 路由，从 api_routes 原样搬出。"""

import logging
from typing import Any

from fastapi import Body, HTTPException, Request
from pydantic import BaseModel, Field

from src.prompts.sections import SectionOrderError
from src.resources.policy import ResourceReadOnlyError
from src.web.resource_metadata import prompt_access, with_resource_access

from .api_route_support import _get_prompt_manager

from .api_router import router

logger = logging.getLogger("src.web.api_routes")

# ============ Rules API ============

def _get_rule_manager(request: Request):
    return getattr(request.app.state, "rule_manager", None)


@router.get("/rules/summary")
async def get_rules_summary(request: Request, agent_type: str | None = None):
    """获取 rules 摘要列表"""
    rm = _get_rule_manager(request)
    if not rm:
        return {"rules": []}
    
    summary = rm.get_rules_summary(agent_type)
    return {"rules": with_resource_access(summary, rm, "rules", "rules")}


@router.get("/rules/stats")
async def get_rules_stats(request: Request):
    """获取 rules 统计信息"""
    rm = _get_rule_manager(request)
    if not rm:
        return {"total": 0}
    
    return rm.get_stats()


# ============ Rules Groups API ============


class CreateRuleGroupRequest(BaseModel):
    id: str
    name: str
    description: str = ""


class UpdateRuleGroupRequest(BaseModel):
    name: str | None = None
    description: str | None = None


@router.get("/rules/groups")
async def list_rule_groups(request: Request):
    """获取所有规则组"""
    rm = _get_rule_manager(request)
    if not rm or not rm.config_manager:
        return {"groups": []}
    return {"groups": with_resource_access(rm.config_manager.get_groups(), rm, "rules", "groups")}


@router.get("/rules/groups/{group_id}/rules")
async def get_rules_in_group(group_id: str, request: Request):
    """获取组内的规则列表"""
    rm = _get_rule_manager(request)
    if not rm or not rm.config_manager:
        raise HTTPException(status_code=500, detail="Rule 管理器未初始化")
    
    rule_ids = rm.config_manager.get_rules_in_group(group_id)
    return {"rule_ids": rule_ids}


@router.post("/rules/groups")
async def create_rule_group(body: CreateRuleGroupRequest, request: Request):
    """创建新规则组"""
    rm = _get_rule_manager(request)
    if not rm or not rm.config_manager:
        raise HTTPException(status_code=500, detail="Rule 管理器未初始化")
    
    group = rm.config_manager.create_group(body.model_dump())
    if not group:
        raise HTTPException(status_code=400, detail=f"规则组 {body.id} 已存在或创建失败")
    
    return {"success": True, "group": group}


@router.put("/rules/groups/{group_id}")
async def update_rule_group(group_id: str, body: UpdateRuleGroupRequest, request: Request):
    """更新规则组"""
    rm = _get_rule_manager(request)
    if not rm or not rm.config_manager:
        raise HTTPException(status_code=500, detail="Rule 管理器未初始化")
    
    updates = {k: v for k, v in body.model_dump().items() if v is not None}
    success = rm.config_manager.update_group(group_id, updates)
    if not success:
        raise HTTPException(status_code=404, detail=f"规则组 {group_id} 不存在")
    
    return {"success": True}


@router.delete("/rules/groups/{group_id}")
async def delete_rule_group(group_id: str, request: Request):
    """删除规则组"""
    rm = _get_rule_manager(request)
    if not rm or not rm.config_manager:
        raise HTTPException(status_code=500, detail="Rule 管理器未初始化")
    
    success = rm.config_manager.delete_group(group_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"规则组 {group_id} 不存在")
    
    return {"success": True, "message": f"规则组 {group_id} 已删除"}


class SetRuleGroupsRequest(BaseModel):
    group_ids: list[str]


@router.put("/rules/{rule_id}/groups")
async def set_rule_groups(rule_id: str, body: SetRuleGroupsRequest, request: Request):
    """设置 rule 所属的组列表"""
    rm = _get_rule_manager(request)
    if not rm or not rm.config_manager:
        raise HTTPException(status_code=500, detail="Rule 管理器未初始化")
    
    success = rm.config_manager.set_rule_group_ids(rule_id, body.group_ids)
    if not success:
        raise HTTPException(status_code=500, detail="设置失败")
    
    return {"success": True, "rule_id": rule_id, "group_ids": body.group_ids}


@router.get("/rules/{rule_id}")
async def get_rule_detail(rule_id: str, request: Request):
    """获取指定 rule 的详细信息"""
    rm = _get_rule_manager(request)
    if not rm:
        raise HTTPException(status_code=404, detail="Rule 管理器未初始化")
    
    rule = rm.get_rule(rule_id)
    if not rule:
        raise HTTPException(status_code=404, detail=f"未找到 rule: {rule_id}")
    
    rule_dict = rule.to_dict()
    
    # 所有配置字段统一从 config 读取
    if rm.config_manager:
        rule_configs = rm.config_manager.get_rule_configs()
        rule_config = rule_configs.get(rule_id, {})
        rule_dict["enabled"] = rule_config.get("enabled", True)
        rule_dict["workflow_only"] = rule_config.get("workflow_only", False)
        rule_dict["agent_types"] = rm.config_manager.get_agent_types(rule_id)
        rule_dict["group_ids"] = rm.config_manager.get_rule_group_ids(rule_id)
        rule_dict["config"] = rm.config_manager.get_config(rule_id)
    else:
        rule_dict["enabled"] = True
        rule_dict["workflow_only"] = False
        rule_dict["agent_types"] = []
        rule_dict["group_ids"] = []
        rule_dict["config"] = {}
    
    return with_resource_access([rule_dict], rm, "rules", "rules")[0]


class AssignRuleRequest(BaseModel):
    agent_types: list[str]


@router.post("/rules/{rule_id}/assign")
async def assign_rule(rule_id: str, body: AssignRuleRequest, request: Request):
    """分配 rule 到 agent 类型"""
    rm = _get_rule_manager(request)
    if not rm:
        raise HTTPException(status_code=500, detail="Rule 管理器未初始化")
    
    if not rm.config_manager:
        raise HTTPException(status_code=500, detail="Rule 配置管理器未初始化")
    
    # 检查 rule 是否存在
    rule = rm.get_rule(rule_id)
    if not rule:
        raise HTTPException(status_code=404, detail=f"Rule {rule_id} 不存在")
    
    # 设置 agent_types
    success = rm.config_manager.set_agent_types(rule_id, body.agent_types)
    if not success:
        raise HTTPException(status_code=500, detail="设置 agent_types 失败")
    
    return {"success": True, "rule_id": rule_id, "agent_types": body.agent_types}


@router.post("/rules/reload")
async def reload_rules(request: Request):
    """重新加载所有 rules"""
    rm = _get_rule_manager(request)
    if not rm:
        raise HTTPException(status_code=500, detail="Rule 管理器未初始化")
    
    rm.reload()
    stats = rm.get_stats()
    return {"success": True, "message": "Rules 已重新加载", "stats": stats}


class CreateRuleRequest(BaseModel):
    id: str
    name: str
    description: str
    content: str
    version: str = "1.0"
    author: str = ""


@router.post("/rules")
async def create_rule(body: CreateRuleRequest, request: Request):
    """创建新 rule"""
    rm = _get_rule_manager(request)
    if not rm:
        raise HTTPException(status_code=500, detail="Rule 管理器未初始化")
    
    # 检查 ID 是否已存在
    if rm.get_rule(body.id):
        raise HTTPException(status_code=400, detail=f"Rule ID 已存在: {body.id}")
    
    rule = rm.create_rule(body.model_dump())
    return {"success": True, "rule": with_resource_access([rule.to_dict()], rm, "rules", "rules")[0]}


class UpdateRuleRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    content: str | None = None
    version: str | None = None
    author: str | None = None


@router.put("/rules/{rule_id}")
async def update_rule(rule_id: str, body: UpdateRuleRequest, request: Request):
    """更新 rule"""
    rm = _get_rule_manager(request)
    if not rm:
        raise HTTPException(status_code=500, detail="Rule 管理器未初始化")
    
    updates = {k: v for k, v in body.model_dump().items() if v is not None}
    
    try:
        rule = rm.update_rule(rule_id, updates)
        return {"success": True, "rule": with_resource_access([rule.to_dict()], rm, "rules", "rules")[0]}
    except ResourceReadOnlyError:
        raise
    except Exception as e:
        logger.exception("更新规则失败")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务日志")


@router.delete("/rules/{rule_id}")
async def delete_rule(rule_id: str, request: Request):
    """删除 rule"""
    rm = _get_rule_manager(request)
    if not rm:
        raise HTTPException(status_code=500, detail="Rule 管理器未初始化")
    
    success = rm.delete_rule(rule_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"未找到 rule: {rule_id}")
    
    return {"success": True, "message": f"Rule {rule_id} 已删除"}


@router.post("/rules/{rule_id}/workflow-only")
async def toggle_rule_workflow_only(rule_id: str, enabled: bool, request: Request):
    """切换 rule 的工作流专属/通用模式"""
    rm = _get_rule_manager(request)
    if not rm:
        raise HTTPException(status_code=500, detail="Rule 管理器未初始化")
    
    if not rm.config_manager:
        raise HTTPException(status_code=500, detail="Rule 配置管理器未初始化")
    
    rule = rm.get_rule(rule_id)
    if not rule:
        raise HTTPException(status_code=404, detail=f"未找到 rule: {rule_id}")
    
    success = rm.config_manager.set_workflow_only(rule_id, enabled)
    if not success:
        raise HTTPException(status_code=500, detail="设置 workflow_only 失败")
    
    return {"success": True, "rule_id": rule_id, "workflow_only": enabled}


# ============ Sections 配置 API ============

class UpdateSectionRequest(BaseModel):
    content: str | None = None
    enabled: bool | None = None
    order: Any = None
    cache_break: bool | None = None
    cache_break_reason: str | None = None
    workflow_only: bool | None = None
    chat_only: bool | None = None
    reason: str | None = None


class UpdateSectionsRequest(BaseModel):
    sections: list[dict] = Field(description="完整的 sections 列表")
    reason: str | None = None


class AddSectionRequest(BaseModel):
    name: str
    content: str = ""
    enabled: bool = True
    order: Any = None
    cache_break: bool = False
    cache_break_reason: str = ""
    workflow_only: bool = False
    chat_only: bool = False


def _get_prompt_manager_for_sections(request: Request, prompt_type: str = "main"):
    """获取统一 PromptManager 实例，各端点自行传递 prompt_type 给方法。"""
    return _get_prompt_manager(request)


@router.get("/prompt-sections/config")
async def get_sections_config(request: Request):
    """获取 sections 配置"""
    prompt_type = request.query_params.get("prompt_type", "main")
    pm = _get_prompt_manager_for_sections(request, prompt_type)
    if not pm:
        raise HTTPException(status_code=500, detail="Prompt 管理器未初始化")
    
    config = pm.get_config(agent_type=prompt_type)
    template_variables = pm.get_template_variables(prompt_type)
    
    return {
        "config": config,
        "has_config": True,
        "template_variables": template_variables, **prompt_access(pm, prompt_type),
    }


class UpdateTemplateVariablesRequest(BaseModel):
    template_variables: list[dict]


@router.put("/prompt-sections/template-variables")
async def update_template_variables(body: UpdateTemplateVariablesRequest, request: Request, prompt_type: str = "main"):
    """更新模板的自定义变量块声明。"""
    pm = _get_prompt_manager_for_sections(request, prompt_type)
    if not pm:
        raise HTTPException(status_code=500, detail="Prompt 管理器未初始化")
    
    success = pm.update_template_variables(body.template_variables, prompt_type)
    if not success:
        raise HTTPException(status_code=400, detail="更新 template_variables 失败")
    
    return {"success": True, "template_variables": body.template_variables}


@router.put("/prompt-sections/{section_name}")
async def update_section(section_name: str, body: UpdateSectionRequest, request: Request, prompt_type: str = "main"):
    """更新单个 section"""
    pm = _get_prompt_manager_for_sections(request, prompt_type)
    if not pm:
        raise HTTPException(status_code=500, detail="Prompt 管理器未初始化")
    
    # 提取 reason 参数
    reason = body.reason or ""
    
    # 从 body 中移除 reason，只保留实际的 section 字段
    updates = {k: v for k, v in body.model_dump().items() if v is not None and k != "reason"}
    
    try:
        success = pm.update_section(section_name, updates, reason=reason, agent_type=prompt_type)
    except SectionOrderError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    
    if not success:
        raise HTTPException(status_code=404, detail=f"Section {section_name} 不存在")

    return {"success": True, "message": f"Section {section_name} 已更新"}


@router.put("/prompt-sections")
async def update_sections(body: UpdateSectionsRequest, request: Request, prompt_type: str = "main"):
    """批量更新 sections"""
    pm = _get_prompt_manager_for_sections(request, prompt_type)
    if not pm:
        raise HTTPException(status_code=500, detail="Prompt 管理器未初始化")
    
    reason = body.reason or ""
    try:
        success = pm.update_sections(body.sections, reason=reason, agent_type=prompt_type)
    except SectionOrderError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    
    if not success:
        raise HTTPException(status_code=400, detail="更新 sections 失败")
    
    return {"success": True, "message": f"已更新 {len(body.sections)} 个 sections"}


@router.post("/prompt-sections")
async def add_section(body: AddSectionRequest, request: Request, prompt_type: str = "main"):
    """添加新 section"""
    pm = _get_prompt_manager_for_sections(request, prompt_type)
    if not pm:
        raise HTTPException(status_code=500, detail="Prompt 管理器未初始化")
    
    section = body.model_dump()
    try:
        success = pm.add_section(section, agent_type=prompt_type)
    except SectionOrderError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    
    if not success:
        raise HTTPException(status_code=400, detail=f"添加 section 失败（可能已存在）")

    return {"success": True, "message": f"已添加 section {body.name}"}


@router.delete("/prompt-sections/{section_name}")
async def delete_section(section_name: str, request: Request, prompt_type: str = "main"):
    """删除 section"""
    pm = _get_prompt_manager_for_sections(request, prompt_type)
    if not pm:
        raise HTTPException(status_code=500, detail="Prompt 管理器未初始化")
    
    success = pm.delete_section(section_name, agent_type=prompt_type)
    
    if not success:
        raise HTTPException(status_code=404, detail=f"Section {section_name} 不存在")

    return {"success": True, "message": f"已删除 section {section_name}"}


@router.post("/prompt-sections/reload")
async def reload_sections(request: Request, prompt_type: str = "main"):
    """重新加载 sections 配置"""
    pm = _get_prompt_manager_for_sections(request, prompt_type)
    if not pm:
        raise HTTPException(status_code=500, detail="Prompt 管理器未初始化")

    pm.reload()

    return {"success": True, "message": "Sections 配置已重新加载"}


@router.post("/prompt-sections/{section_name}/rename")
async def rename_section(section_name: str, request: Request, new_name: str = Body(..., embed=True), prompt_type: str = "main"):
    """重命名 section"""
    pm = _get_prompt_manager_for_sections(request, prompt_type)
    if not pm:
        raise HTTPException(status_code=500, detail="Prompt 管理器未初始化")
    
    success = pm.rename_section(section_name, new_name, agent_type=prompt_type)
    
    if not success:
        raise HTTPException(status_code=400, detail=f"重命名失败：section {section_name} 不存在或新名称 {new_name} 已存在")

    return {"success": True, "message": f"已将 section {section_name} 重命名为 {new_name}"}

