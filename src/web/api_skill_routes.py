"""Skill 和会话工作区路由，从 api_routes 原样搬出。"""

import logging

from fastapi import HTTPException, Request
from pydantic import BaseModel, Field

from src.agent.session_access import access_session
from src.resources.policy import ResourceReadOnlyError
from src.web.resource_metadata import with_resource_access

from .api_route_support import _get_session_manager, web_principal

from .api_router import router

logger = logging.getLogger("src.web.api_routes")

def _get_skill_manager(request: Request):

    return getattr(request.app.state, "skill_manager", None)


# ============ Skills API ============

@router.get("/skills")
async def list_skills(request: Request, agent_type: str | None = None, category: str | None = None):
    """获取所有 skills 或按条件筛选"""
    sm = _get_skill_manager(request)
    if not sm:
        return {"skills": [], "total": 0}
    
    if category:
        from src.skills.models import SkillCategory
        try:
            cat = SkillCategory(category)
            skills = sm.list_by_category(cat, enabled_only=False)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"无效的分类: {category}")
    elif agent_type:
        skills = sm.list_by_agent_type(agent_type, enabled_only=False)
    else:
        skills = sm.list_all(enabled_only=False)
    
    return {
        "skills": with_resource_access([s.to_dict() for s in skills], sm, "skills", "skills"),
        "total": len(skills),
    }


@router.get("/skills/summary")
async def get_skills_summary(request: Request, agent_type: str | None = None):
    """获取 skills 摘要信息（不含完整内容）"""
    sm = _get_skill_manager(request)
    if not sm:
        return {"skills": [], "total": 0}
    
    summary = sm.get_skills_summary(agent_type=agent_type)
    return {"skills": with_resource_access(summary, sm, "skills", "skills"), "total": len(summary)}


@router.get("/skills/stats")
async def get_skills_stats(request: Request):
    """获取 skills 统计信息"""
    sm = _get_skill_manager(request)
    if not sm:
        return {"total": 0, "enabled": 0, "disabled": 0, "by_category": {}}
    
    return sm.get_stats()


# ============ Skills Groups API ============

class CreateSkillGroupRequest(BaseModel):
    id: str
    name: str
    description: str = ""


class UpdateSkillGroupRequest(BaseModel):
    name: str | None = None
    description: str | None = None


@router.get("/skills/groups")
async def list_skill_groups(request: Request):
    """获取所有技能组"""
    sm = _get_skill_manager(request)
    if not sm or not sm.config_manager:
        return {"groups": []}
    return {"groups": with_resource_access(sm.config_manager.get_groups(), sm, "skills", "groups")}


@router.get("/skills/groups/{group_id}/skills")
async def get_skills_in_group(group_id: str, request: Request):
    """获取组内的技能列表"""
    sm = _get_skill_manager(request)
    if not sm or not sm.config_manager:
        raise HTTPException(status_code=500, detail="Skill 管理器未初始化")
    
    skill_ids = sm.config_manager.get_skills_in_group(group_id)
    return {"skill_ids": skill_ids}


@router.post("/skills/groups")
async def create_skill_group(body: CreateSkillGroupRequest, request: Request):
    """创建新技能组"""
    sm = _get_skill_manager(request)
    if not sm or not sm.config_manager:
        raise HTTPException(status_code=500, detail="Skill 管理器未初始化")
    
    group = sm.config_manager.create_group(body.model_dump())
    if not group:
        raise HTTPException(status_code=400, detail=f"技能组 {body.id} 已存在或创建失败")
    
    return {"success": True, "group": group}


@router.put("/skills/groups/{group_id}")
async def update_skill_group(group_id: str, body: UpdateSkillGroupRequest, request: Request):
    """更新技能组"""
    sm = _get_skill_manager(request)
    if not sm or not sm.config_manager:
        raise HTTPException(status_code=500, detail="Skill 管理器未初始化")
    
    updates = {k: v for k, v in body.model_dump().items() if v is not None}
    success = sm.config_manager.update_group(group_id, updates)
    if not success:
        raise HTTPException(status_code=404, detail=f"技能组 {group_id} 不存在")
    
    return {"success": True}


@router.delete("/skills/groups/{group_id}")
async def delete_skill_group(group_id: str, request: Request):
    """删除技能组"""
    sm = _get_skill_manager(request)
    if not sm or not sm.config_manager:
        raise HTTPException(status_code=500, detail="Skill 管理器未初始化")
    
    success = sm.config_manager.delete_group(group_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"技能组 {group_id} 不存在")
    
    return {"success": True, "message": f"技能组 {group_id} 已删除"}


class SetSkillGroupsRequest(BaseModel):
    group_ids: list[str]


@router.put("/skills/{skill_id}/groups")
async def set_skill_groups(skill_id: str, body: SetSkillGroupsRequest, request: Request):
    """设置 skill 所属的组列表"""
    sm = _get_skill_manager(request)
    if not sm or not sm.config_manager:
        raise HTTPException(status_code=500, detail="Skill 管理器未初始化")
    
    success = sm.config_manager.set_skill_group_ids(skill_id, body.group_ids)
    if not success:
        raise HTTPException(status_code=500, detail="设置失败")
    
    return {"success": True, "skill_id": skill_id, "group_ids": body.group_ids}


@router.get("/skills/{skill_id}")
async def get_skill_detail(skill_id: str, request: Request):
    """获取指定 skill 的详细信息"""
    sm = _get_skill_manager(request)
    if not sm:
        raise HTTPException(status_code=404, detail="Skill 管理器未初始化")
    
    skill = sm.get_skill(skill_id)
    if not skill:
        raise HTTPException(status_code=404, detail=f"未找到 skill: {skill_id}")
    
    skill_dict = skill.to_dict()
    skill_dict["resource_owner"] = skill.metadata.get("resource_owner", "user")
    skill_dict["resource_read_only"] = skill.metadata.get(
        "resource_read_only", False
    )
    
    # 添加配置信息
    if sm.config_manager:
        skill_dict["auto_inject"] = sm.config_manager.should_auto_inject(skill_id)
        skill_dict["group_ids"] = sm.config_manager.get_skill_group_ids(skill_id)
        skill_dict["config"] = sm.config_manager.get_config(skill_id)
        # config 中的 workflow_only 覆盖 frontmatter 默认值
        wf_only = sm.config_manager.get_workflow_only(skill_id)
        if wf_only is not None:
            skill_dict["workflow_only"] = wf_only
        skill_dict["scope_override"] = sm.config_manager.get_scope_override(skill_id)
    else:
        skill_dict["auto_inject"] = False
        skill_dict["group_ids"] = []
        skill_dict["config"] = {}
    
    return with_resource_access([skill_dict], sm, "skills", "skills")[0]


class CreateSkillRequest(BaseModel):
    id: str
    name: str
    description: str = ""
    content: str = ""
    category: str = "uncategorized"
    agent_types: list[str] = Field(default_factory=list)
    priority: int = 50
    tags: list[str] = Field(default_factory=list)
    enabled: bool = True
    version: str = ""
    author: str = ""
    language: str = ""
    scope: str = "all"
    license: str = ""
    compatibility: str = ""
    requires_core: str = ""
    allowed_tools: list[str] = Field(default_factory=list)
    required_tools: list[str] = Field(default_factory=list)
    required_plugins: list[str] = Field(default_factory=list)
    required_apps: list[str] = Field(default_factory=list)


@router.post("/skills")
async def create_skill(body: CreateSkillRequest, request: Request):
    """创建新 skill"""
    sm = _get_skill_manager(request)
    if not sm:
        raise HTTPException(status_code=500, detail="Skill 管理器未初始化")
    
    # 检查 ID 是否已存在
    if sm.get_skill(body.id):
        raise HTTPException(status_code=400, detail=f"Skill ID 已存在: {body.id}")
    
    skill = sm.create_skill(body.model_dump())
    return {"success": True, "skill": with_resource_access([skill.to_dict()], sm, "skills", "skills")[0]}


class UpdateSkillRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    content: str | None = None
    category: str | None = None
    agent_types: list[str] | None = None
    priority: int | None = None
    tags: list[str] | None = None
    enabled: bool | None = None
    version: str | None = None
    author: str | None = None
    language: str | None = None
    scope: str | None = None
    license: str | None = None
    compatibility: str | None = None
    requires_core: str | None = None
    allowed_tools: list[str] | None = None
    required_tools: list[str] | None = None
    required_plugins: list[str] | None = None
    required_apps: list[str] | None = None


@router.put("/skills/{skill_id}")
async def update_skill(skill_id: str, body: UpdateSkillRequest, request: Request):
    """更新 skill"""
    sm = _get_skill_manager(request)
    if not sm:
        raise HTTPException(status_code=500, detail="Skill 管理器未初始化")
    
    updates = {k: v for k, v in body.model_dump().items() if v is not None}
    enabled = updates.pop("enabled", None)
    priority = updates.pop("priority", None)
    if priority is not None and not 0 <= priority <= 100:
        raise HTTPException(status_code=422, detail="优先级必须在 0 到 100 之间")
    try:
        skill = sm.update_skill(skill_id, updates) if updates else sm.get_skill(skill_id)
    except ResourceReadOnlyError:
        raise
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    
    if not skill:
        raise HTTPException(status_code=404, detail=f"未找到 skill: {skill_id}")
    if enabled is not None and not sm.toggle_skill(skill_id, enabled):
        raise HTTPException(status_code=500, detail="设置启用状态失败")
    if priority is not None:
        if not sm.config_manager or not sm.config_manager.set_priority(skill_id, priority):
            raise HTTPException(status_code=500, detail="设置优先级失败")
        skill.priority = priority
    
    return {"success": True, "skill": with_resource_access([skill.to_dict()], sm, "skills", "skills")[0]}


@router.delete("/skills/{skill_id}")
async def delete_skill(skill_id: str, request: Request):
    """删除 skill"""
    sm = _get_skill_manager(request)
    if not sm:
        raise HTTPException(status_code=500, detail="Skill 管理器未初始化")
    
    try:
        success = sm.delete_skill(skill_id)
    except ResourceReadOnlyError:
        raise
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail="无法删除该 Skill，请稍后重试") from exc
    if not success:
        raise HTTPException(status_code=404, detail=f"未找到 skill: {skill_id}")
    
    return {"success": True, "message": f"Skill {skill_id} 已删除"}


@router.post("/skills/{skill_id}/toggle")
async def toggle_skill(skill_id: str, enabled: bool, request: Request):
    """启用/禁用 skill"""
    sm = _get_skill_manager(request)
    if not sm:
        raise HTTPException(status_code=500, detail="Skill 管理器未初始化")
    
    success = sm.toggle_skill(skill_id, enabled)
    if not success:
        raise HTTPException(status_code=404, detail=f"未找到 skill: {skill_id}")
    
    return {"success": True, "message": f"Skill {skill_id} 已{'启用' if enabled else '禁用'}"}


@router.post("/skills/{skill_id}/workflow-only")
async def toggle_skill_workflow_only(skill_id: str, enabled: bool, request: Request):
    """切换 skill 的工作流专属/通用模式"""
    sm = _get_skill_manager(request)
    if not sm:
        raise HTTPException(status_code=500, detail="Skill 管理器未初始化")
    
    if not sm.config_manager:
        raise HTTPException(status_code=500, detail="Skill 配置管理器未初始化")
    
    skill = sm.get_skill(skill_id)
    if not skill:
        raise HTTPException(status_code=404, detail=f"未找到 skill: {skill_id}")
    
    success = sm.config_manager.set_workflow_only(skill_id, enabled)
    if not success:
        raise HTTPException(status_code=500, detail="设置 workflow_only 失败")
    
    return {"success": True, "skill_id": skill_id, "workflow_only": enabled}


@router.post("/skills/{skill_id}/priority")
async def set_skill_priority(skill_id: str, priority: int, request: Request):
    """设置 Skill 的本地注入优先级。"""
    sm = _get_skill_manager(request)
    if not sm or not sm.config_manager:
        raise HTTPException(status_code=500, detail="Skill 配置管理器未初始化")
    if sm.get_skill(skill_id) is None:
        raise HTTPException(status_code=404, detail=f"未找到 skill: {skill_id}")
    if not 0 <= priority <= 100:
        raise HTTPException(status_code=422, detail="优先级必须在 0 到 100 之间")
    if not sm.config_manager.set_priority(skill_id, priority):
        raise HTTPException(status_code=500, detail="设置优先级失败")
    sm.reload()
    return {"success": True, "skill_id": skill_id, "priority": priority}


@router.post("/skills/reload")
async def reload_skills(request: Request):
    """重新加载所有 skills"""
    sm = _get_skill_manager(request)
    if not sm:
        raise HTTPException(status_code=500, detail="Skill 管理器未初始化")
    
    sm.reload()
    stats = sm.get_stats()
    return {"success": True, "message": "Skills 已重新加载", "stats": stats}


# ============ Workspace API ============



@router.get("/workspace/{session_id}/tree")

async def get_workspace_tree(session_id: str, request: Request):

    """获取 session 的 workspace 文件树"""

    sm = _get_session_manager(request)

    session = access_session(sm, session_id, principal=web_principal(request), check_entry=False)

    if not session:

        raise HTTPException(status_code=404, detail=f"未找到会话 {session_id}")

    if not session.workspace_path:

        raise HTTPException(status_code=400, detail=f"会话 {session_id} 没有 workspace")



    import os

    workspace = session.workspace_path

    skip_dirs = {'.git', 'node_modules', '__pycache__', '.venv', 'dist', 'build'}

    entries = []

    max_entries = 500



    try:

        for root, dirs, files in os.walk(workspace):

            dirs[:] = [d for d in sorted(dirs) if d not in skip_dirs]

            rel_root = os.path.relpath(root, workspace)

            if rel_root == ".":

                rel_root = ""

            for d in dirs:

                rel_path = os.path.join(rel_root, d) if rel_root else d

                entries.append({"path": rel_path, "type": "directory"})

                if len(entries) >= max_entries:

                    break

            for f in sorted(files):

                rel_path = os.path.join(rel_root, f) if rel_root else f

                entries.append({"path": rel_path, "type": "file"})

                if len(entries) >= max_entries:

                    break

            if len(entries) >= max_entries:

                break



        return {"workspace": workspace, "entries": entries, "total": len(entries)}

    except Exception as e:
        logger.exception("获取 workspace 文件列表失败")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务日志")





@router.get("/workspace/{session_id}/file")

async def get_workspace_file(session_id: str, path: str, request: Request):

    """读取 workspace 中指定文件内容"""

    sm = _get_session_manager(request)

    session = access_session(sm, session_id, principal=web_principal(request), check_entry=False)

    if not session:

        raise HTTPException(status_code=404, detail=f"未找到会话 {session_id}")

    if not session.workspace_path:

        raise HTTPException(status_code=400, detail=f"会话 {session_id} 没有 workspace")



    from src.core.workspace_guard import WorkspaceGuard

    guard = WorkspaceGuard()

    result = guard.validate_path(session.workspace_path, path)

    if not result.allowed:

        raise HTTPException(status_code=403, detail=result.reason)



    abs_path = guard.get_effective_path(session.workspace_path, path)

    if not abs_path or not abs_path.exists():

        raise HTTPException(status_code=404, detail=f"文件不存在: {path}")

    if not abs_path.is_file():

        raise HTTPException(status_code=400, detail=f"不是文件: {path}")



    import src.config as cfg

    if abs_path.stat().st_size > cfg.CODING_MAX_FILE_SIZE:

        raise HTTPException(status_code=413, detail="文件过大")



    try:

        content = abs_path.read_text(encoding="utf-8", errors="replace")

        return {"path": path, "content": content, "size": len(content)}

    except Exception as e:
        logger.exception("读取 workspace 文件失败")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务日志")



class AssignSkillRequest(BaseModel):
    agent_types: list[str]
    priority: int | None = None


@router.post("/skills/{skill_id}/assign")
async def assign_skill(skill_id: str, body: AssignSkillRequest, request: Request):
    """分配 skill 到 agent 类型"""
    sm = _get_skill_manager(request)
    if not sm:
        raise HTTPException(status_code=500, detail="Skill 管理器未初始化")
    
    if not sm.config_manager:
        raise HTTPException(status_code=500, detail="Skill 配置管理器未初始化")
    
    # 检查 skill 是否存在
    skill = sm.get_skill(skill_id)
    if not skill:
        raise HTTPException(status_code=404, detail=f"Skill {skill_id} 不存在")
    
    # 设置 agent_types
    success = sm.config_manager.set_agent_types(skill_id, body.agent_types)
    if not success:
        raise HTTPException(status_code=500, detail="设置 agent_types 失败")
    
    # 设置 priority（如果提供）
    if body.priority is not None:
        success = sm.config_manager.set_priority(skill_id, body.priority)
        if not success:
            raise HTTPException(status_code=500, detail="设置 priority 失败")
    
    return {"success": True, "skill_id": skill_id, "agent_types": body.agent_types, "priority": body.priority}


@router.post("/skills/{skill_id}/auto-inject")
async def set_auto_inject(skill_id: str, request: Request, enabled: bool = True):
    """设置 skill 的自动注入配置"""
    sm = _get_skill_manager(request)
    if not sm:
        raise HTTPException(status_code=500, detail="Skill 管理器未初始化")
    
    if not sm.config_manager:
        raise HTTPException(status_code=500, detail="Skill 配置管理器未初始化")
    
    # 检查 skill 是否存在
    skill = sm.get_skill(skill_id)
    if not skill:
        raise HTTPException(status_code=404, detail=f"Skill {skill_id} 不存在")
    
    success = sm.config_manager.set_auto_inject(skill_id, enabled)
    if not success:
        raise HTTPException(status_code=500, detail="设置失败")
    
    return {"success": True, "skill_id": skill_id, "auto_inject": enabled}

