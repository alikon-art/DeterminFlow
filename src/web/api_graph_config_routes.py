"""图结构、事件、编排预览、配置和审批路由，从 api_routes 原样搬出。"""

import logging
from typing import Any

from fastapi import HTTPException, Request
from pydantic import BaseModel, Field

from src.web.event_bus import event_bus

from .api_route_support import _get_prompt_manager

from .api_router import router

logger = logging.getLogger("src.web.api_routes")

@router.get("/graph/structure")

async def get_graph_structure(request: Request):

    """获取 LangGraph 图结构定义（统一 llm ↔ tools 双节点图）"""

    graph = {

        "name": "Agent Graph",

        "description": "所有 Agent 共用的 graph 结构，llm ↔ tools 双节点循环",

        "nodes": [

            {"id": "llm", "label": "LLM", "type": "llm", "description": "调用 LLM 获取响应，绑定所有工具"},

            {"id": "tools", "label": "Tools", "type": "tool", "description": "ToolNode 自动执行所有 tool_calls"},

        ],

        "edges": [

            {"source": "__start__", "target": "llm", "label": "入口"},

            {"source": "llm", "target": "tools", "label": "has tool_calls & remaining > 0", "conditional": True},

            {"source": "llm", "target": "__end__", "label": "no tool_calls / no remaining", "conditional": True},

            {"source": "tools", "target": "llm", "label": "工具执行完成"},

        ],

    }

    return {"graph": graph}





@router.get("/events/recent")

async def get_recent_events(limit: int = 50, event_type: str | None = None):

    """获取最近的事件日志"""

    events = event_bus.get_recent_events(limit=limit, event_type=event_type)

    return {"events": events, "total": len(events)}





# ============ 编排预览 API ============



class OrchestrationPreviewRequest(BaseModel):

    section_names: list[str] = Field(description="按顺序排列的 section 名称列表")

    custom_sections: list[dict] = Field(default_factory=list, description="自定义 section [{name, content}]")





@router.post("/orchestration/preview")

async def orchestration_preview(body: OrchestrationPreviewRequest, request: Request):

    """

    根据前端编排的 section 顺序，组装 effective prompt 并返回预览。



    接收 section 名称列表（顺序即最终 prompt 顺序），

    返回组装后的完整 prompt 文本和 token 统计。

    """

    pm = _get_prompt_manager(request)

    orchestrator = getattr(request.app.state, "prompt_orchestrator", None)

    if orchestrator is None:

        from src.prompts import create_orchestrator

        orchestrator = create_orchestrator(pm)



    # 获取所有默认 section 的完整信息

    all_sections = orchestrator.dump_sections()

    section_map = {s["name"]: s for s in all_sections}



    # 按前端指定的顺序组装

    ordered_parts = []

    section_details = []



    for name in body.section_names:

        if name in section_map:

            sec = section_map[name]

            ordered_parts.append(sec["content"])

            section_details.append({

                "name": sec["name"],

                "token_estimate": sec["token_estimate"],

                "cache_break": sec["cache_break"],

            })



    # 追加自定义 section

    for cs in body.custom_sections:

        content = cs.get("content", "")

        if content.strip():

            from src.core.token_count import count_text

            ordered_parts.append(content)

            section_details.append({

                "name": cs.get("name", "custom"),

                "token_estimate": count_text(content),

                "cache_break": False,

            })



    effective_prompt = "\n\n".join(ordered_parts)

    from src.core.token_count import count_text

    total_tokens = count_text(effective_prompt)



    return {

        "effective_prompt": effective_prompt,

        "total_tokens": total_tokens,

        "sections": section_details,

        "sections_count": len(section_details),

    }





# ============ 配置管理 API ============



class UpdateConfigRequest(BaseModel):

    updates: dict[str, Any] = Field(description="要更新的配置项 {key: value}")

    persist: bool = Field(default=True, description="是否持久化到 .env 文件")





@router.get("/config")

async def get_config():

    """获取所有运行时配置项（敏感字段脱敏）"""

    from src.config import get_all_config, CONFIG_ITEMS

    return {

        "config": get_all_config(),

        "meta": CONFIG_ITEMS,

    }





@router.put("/config")

async def update_config_api(body: UpdateConfigRequest, request: Request):

    """批量更新运行时配置项，可选持久化到 .env"""

    from src.config import update_config

    workspace_base = None
    if "CODING_WORKSPACE_BASE" in body.updates:
        from src.core.workspace_manager import resolve_workspace_base_path

        try:
            workspace_base = resolve_workspace_base_path(
                str(body.updates["CODING_WORKSPACE_BASE"])
            )
            workspace_base.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Workspace 存储根目录不可用: {exc}",
            ) from exc



    result = update_config(body.updates, persist=body.persist)

    if workspace_base is not None:
        managers = [getattr(request.app.state, "workspace_manager", None)]
        workflow_manager = getattr(request.app.state, "workflow_manager", None)
        managers.append(getattr(workflow_manager, "_ws_manager", None))
        refreshed: set[int] = set()
        for manager in managers:
            if manager is None or id(manager) in refreshed:
                continue
            manager.set_base_dir(workspace_base)
            refreshed.add(id(manager))



    # 如果更新了 TEMPERATURE，同步到当前 LLM 实例

    if "TEMPERATURE" in body.updates:

        llm = getattr(request.app.state, "llm", None)

        if llm is not None:

            import src.config as cfg

            llm.temperature = cfg.TEMPERATURE

            logger.info(f"LLM 温度已同步更新为: {cfg.TEMPERATURE}")



    return {"success": True, "config": result}





# ============ 审批 API ============



@router.get("/approvals/pending")

async def get_pending_approvals(request: Request):

    """获取所有待审批请求"""

    approval_mgr = getattr(request.app.state, "approval_manager", None)

    if not approval_mgr:

        return {"approvals": [], "total": 0}

    pending = approval_mgr.get_pending()

    return {"approvals": pending, "total": len(pending)}





class ApprovalRejectRequest(BaseModel):

    reason: str = ""





@router.post("/approvals/{request_id}/approve")

async def approve_request(request_id: str, request: Request):

    """批准审批请求"""

    approval_mgr = getattr(request.app.state, "approval_manager", None)

    if not approval_mgr:

        raise HTTPException(status_code=500, detail="审批管理器未初始化")

    success = approval_mgr.approve(request_id)

    if not success:

        raise HTTPException(status_code=404, detail=f"未找到待审批请求: {request_id}")

    return {"success": True, "message": f"请求 {request_id} 已批准"}





@router.post("/approvals/{request_id}/reject")

async def reject_request(request_id: str, body: ApprovalRejectRequest, request: Request):

    """拒绝审批请求"""

    approval_mgr = getattr(request.app.state, "approval_manager", None)

    if not approval_mgr:

        raise HTTPException(status_code=500, detail="审批管理器未初始化")

    success = approval_mgr.reject(request_id, reason=body.reason)

    if not success:

        raise HTTPException(status_code=404, detail=f"未找到待审批请求: {request_id}")

    return {"success": True, "message": f"请求 {request_id} 已拒绝"}

