"""工作流脚本库路由和全局任务路由，从 workflow_routes 原样搬出。"""

from __future__ import annotations

import re

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from .workflow_access import _get_manager
from .workflow_router import router

_SCRIPT_NAME_RE = re.compile(r"^[\w][\w\-]*$")

# ============================================================
# 全局任务历史 API（跨工作流）
# ============================================================

tasks_router = APIRouter(prefix="/api", tags=["tasks"])


# ============================================================
# 脚本库 API（data/script-library/）
# ============================================================

import shutil
from src.workflow.script_library import get_script_library


@router.get("/script-library/groups")
async def list_script_library_groups(request: Request):
    """列出脚本库所有分组（子目录名）。"""
    return get_script_library().list_groups()


@router.get("/script-library/scripts")
async def list_script_library_scripts(request: Request, group: str = ""):
    """列出脚本库所有脚本（含分组信息），可按分组过滤。
    
    返回格式：[{group: "utils", name: "deploy", script_type: "shell"}, ...]
    """
    return get_script_library().list_scripts(group)


@router.get("/script-library/{group}/{script_name}/script")
async def get_library_script_content(group: str, script_name: str,
                                      request: Request, type: str = "shell"):
    """读取脚本库脚本文件内容。"""
    if not _SCRIPT_NAME_RE.match(script_name):
        raise HTTPException(status_code=400, detail=f"脚本名包含非法字符: {script_name}")
    ext_map = {"shell": "sh", "python": "py"}
    if type not in ext_map:
        raise HTTPException(status_code=400, detail=f"不支持的脚本类型: {type}")
    ext = ext_map[type]
    try:
        location = get_script_library().resolve_file(group, script_name, f"{script_name}.{ext}")
    except ValueError:
        raise HTTPException(status_code=400, detail=f"非法的脚本库路径: {group}/{script_name}")
    if location is None:
        return {"content": "", "exists": False}
    script_path = location.directory / f"{script_name}.{ext}"
    try:
        content = script_path.read_text(encoding="utf-8")
        return {"content": content, "exists": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"读取脚本失败: {e}")


class LibraryScriptUpdateRequest(BaseModel):
    content: str = Field(description="脚本内容")


@router.put("/script-library/{group}/{script_name}/script")
async def update_library_script_content(group: str, script_name: str,
                                         request: Request, body: LibraryScriptUpdateRequest,
                                         type: str = "shell"):
    """创建/更新脚本库脚本文件。"""
    if not _SCRIPT_NAME_RE.match(script_name):
        raise HTTPException(status_code=400, detail=f"脚本名包含非法字符: {script_name}")
    ext_map = {"shell": "sh", "python": "py"}
    if type not in ext_map:
        raise HTTPException(status_code=400, detail=f"不支持的脚本类型: {type}")
    ext = ext_map[type]
    try:
        script_dir = get_script_library().writable_directory(group, script_name)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"非法的脚本库路径: {group}/{script_name}")
    script_path = script_dir / f"{script_name}.{ext}"
    script_dir.mkdir(parents=True, exist_ok=True)
    try:
        script_path.write_text(body.content, encoding="utf-8")
        return {"success": True, "message": f"脚本已保存: {script_path}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"保存脚本失败: {e}")


@router.delete("/script-library/{group}/{script_name}")
async def delete_library_script(group: str, script_name: str,
                                 request: Request):
    """删除脚本库脚本（含整个子目录）。"""
    if not _SCRIPT_NAME_RE.match(script_name):
        raise HTTPException(status_code=400, detail=f"脚本名包含非法字符: {script_name}")
    catalog = get_script_library()
    try:
        script_dir = catalog.writable_directory(group, script_name)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"非法的脚本库路径: {group}/{script_name}")
    if not script_dir.exists():
        return {"success": True, "message": "脚本不存在"}
    try:
        shutil.rmtree(script_dir)
        # 如果分组目录为空，也清理它
        group_dir = catalog.writable_group(group)
        if group_dir.exists() and not any(group_dir.iterdir()):
            group_dir.rmdir()
        return {"success": True, "message": f"脚本已删除: {group}/{script_name}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"删除脚本失败: {e}")


@router.get("/script-library/{group}/{script_name}/meta")
async def get_library_script_meta(group: str, script_name: str,
                                   request: Request):
    """读取脚本库脚本的 SCRIPT.md 元信息。"""
    try:
        location = get_script_library().resolve_file(group, script_name, "SCRIPT.md")
    except ValueError:
        raise HTTPException(status_code=400, detail=f"非法的脚本库路径: {group}/{script_name}")
    if location is None:
        return {"content": "", "exists": False}
    meta_path = location.directory / "SCRIPT.md"
    try:
        content = meta_path.read_text(encoding="utf-8")
        return {"content": content, "exists": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"读取元信息失败: {e}")


class LibraryMetaUpdateRequest(BaseModel):
    content: str = Field(description="SCRIPT.md 内容")


@router.put("/script-library/{group}/{script_name}/meta")
async def update_library_script_meta(group: str, script_name: str,
                                      request: Request, body: LibraryMetaUpdateRequest):
    """更新脚本库脚本的 SCRIPT.md 元信息。"""
    try:
        script_dir = get_script_library().writable_directory(group, script_name)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"非法的脚本库路径: {group}/{script_name}")
    script_dir.mkdir(parents=True, exist_ok=True)
    meta_path = script_dir / "SCRIPT.md"
    try:
        meta_path.write_text(body.content, encoding="utf-8")
        return {"success": True, "message": f"元信息已保存: {meta_path}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"保存元信息失败: {e}")


@router.delete("/script-library/{group}")
async def delete_library_group(group: str, request: Request):
    """删除脚本库分组（仅当分组为空时允许）。"""
    try:
        group_dir = get_script_library().writable_group(group)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"非法的脚本库分组: {group}")
    if not group_dir.exists():
        return {"success": True, "message": "分组不存在"}
    if any(group_dir.iterdir()):
        raise HTTPException(status_code=400, detail="分组不为空，请先删除组内所有脚本")
    try:
        group_dir.rmdir()
        return {"success": True, "message": f"分组已删除: {group}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"删除分组失败: {e}")


@tasks_router.get("/tasks")
async def list_all_tasks(request: Request,
                         status: str = "",
                         search: str = "",
                         sort_by: str = "created_at",
                         sort_order: str = "desc",
                         page: int = 1,
                         page_size: int = 20,
                         workflow_id: str = "",
                         main_session_id: str = ""):
    """列出全部工作流的所有任务（全局任务历史），支持筛选/排序/搜索/分页。

    Query params:
        status: 状态过滤
        search: 搜索关键词（匹配名称/task_id/模板名称/workflow_id）
        sort_by: 排序字段（created_at/started_at/completed_at/status/name/workflow_name）
        sort_order: asc 或 desc
        page / page_size: 分页
        workflow_id: 按工作流过滤（可选）
        main_session_id: 按任务所属 Main 会话过滤（可选）
    """
    mgr = _get_manager(request)
    return mgr.list_all_tasks(
        status=status,
        search=search,
        sort_by=sort_by,
        sort_order=sort_order,
        page=page,
        page_size=page_size,
        workflow_id=workflow_id,
        main_session_id=main_session_id,
    )
