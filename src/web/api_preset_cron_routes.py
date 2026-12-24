"""预设短语、用户消息注入和 Cron 路由，从 api_routes 原样搬出。"""

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import Body, HTTPException, Request
from pydantic import BaseModel

from src.agent import turn_activity
from src.config import USER_INJECTION_CONFIG_FILE
from src.web.resource_metadata import with_resource_access

from .api_route_support import (
    _get_session_manager,
    _runtime_draining_response,
    _validate_requested_agent_type,
)

from .api_router import router

logger = logging.getLogger("src.web.api_routes")

# ============ 预设短语 API ============


def _load_preset_phrases(request: Request) -> list[dict]:
    return request.app.state.preset_phrases_store.load().get("phrases", [])


def _save_preset_phrases(request: Request, phrases: list[dict]) -> None:
    request.app.state.preset_phrases_store.save({"phrases": phrases})


@router.get("/preset-phrases")
async def list_preset_phrases(request: Request):
    """获取所有预设短语"""
    return with_resource_access(_load_preset_phrases(request), request.app.state.preset_phrases_store, "preset_phrases", "phrases")


@router.post("/preset-phrases")
async def create_preset_phrase(request: Request, body: dict = Body(...)):
    """新增预设短语"""
    label = body.get("label", "").strip()
    content = body.get("content", "").strip()
    if not label or not content:
        raise HTTPException(status_code=400, detail="label 和 content 不能为空")
    phrases = _load_preset_phrases(request)
    new_phrase = {
        "id": uuid.uuid4().hex[:12],
        "label": label,
        "content": content,
    }
    phrases.append(new_phrase)
    _save_preset_phrases(request, phrases)
    return with_resource_access([new_phrase], request.app.state.preset_phrases_store, "preset_phrases", "phrases")[0]


@router.put("/preset-phrases/{phrase_id}")
async def update_preset_phrase(phrase_id: str, request: Request, body: dict = Body(...)):
    """更新预设短语"""
    request.app.state.preset_phrases_store.assert_writable("phrases", phrase_id, body)
    phrases = _load_preset_phrases(request)
    for phrase in phrases:
        if phrase.get("id") == phrase_id:
            if "label" in body:
                phrase["label"] = body["label"].strip()
            if "content" in body:
                phrase["content"] = body["content"].strip()
            _save_preset_phrases(request, phrases)
            return with_resource_access([phrase], request.app.state.preset_phrases_store, "preset_phrases", "phrases")[0]
    raise HTTPException(status_code=404, detail=f"未找到预设短语 {phrase_id}")


@router.delete("/preset-phrases/{phrase_id}")
async def delete_preset_phrase(phrase_id: str, request: Request):
    """删除预设短语"""
    request.app.state.preset_phrases_store.assert_writable("phrases", phrase_id, operation="delete")
    phrases = _load_preset_phrases(request)
    new_phrases = [p for p in phrases if p.get("id") != phrase_id]
    if len(new_phrases) == len(phrases):
        raise HTTPException(status_code=404, detail=f"未找到预设短语 {phrase_id}")
    _save_preset_phrases(request, new_phrases)
    return {"success": True}


# ============ 用户消息注入 API ============

def _load_user_injection_config() -> dict:
    """加载用户消息注入配置"""
    if not USER_INJECTION_CONFIG_FILE.exists():
        return {"sections": []}
    try:
        with open(USER_INJECTION_CONFIG_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        logger.warning(f"读取用户消息注入配置文件失败: {USER_INJECTION_CONFIG_FILE}")
        return {"sections": []}


def _save_user_injection_config(config: dict) -> None:
    """保存用户消息注入配置（原子写入）"""
    USER_INJECTION_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = USER_INJECTION_CONFIG_FILE.with_suffix('.json.tmp')
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        os.replace(str(tmp_path), str(USER_INJECTION_CONFIG_FILE))
    except (IOError, OSError) as e:
        logger.error(f"保存用户消息注入配置失败: {USER_INJECTION_CONFIG_FILE} | {e}")
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@router.get("/user-injection")
async def get_user_injection_sections():
    """获取用户消息注入配置"""
    config = _load_user_injection_config()
    return {
        "sections": config.get("sections", []),
        "version": config.get("version", "1.0"),
        "last_updated": config.get("last_updated", ""),
    }


@router.put("/user-injection")
async def update_user_injection_sections(body: dict[str, Any]):
    """更新用户消息注入配置"""
    sections = body.get("sections", [])
    
    # 验证sections格式
    for section in sections:
        if "name" not in section:
            raise HTTPException(status_code=400, detail="每个section必须包含name字段")
    
    # 加载现有配置
    config = _load_user_injection_config()
    
    # 更新配置
    config["sections"] = sections
    config["last_updated"] = datetime.now(timezone.utc).isoformat()
    
    # 保存配置
    _save_user_injection_config(config)
    
    return {"success": True, "message": "用户消息注入配置已更新"}


@router.post("/user-injection/sections")
async def add_user_injection_section(body: dict[str, Any]):
    """添加新的用户消息注入section"""
    name = body.get("name", "").strip()
    content = body.get("content", "").strip()
    
    if not name:
        raise HTTPException(status_code=400, detail="section名称不能为空")
    
    # 加载现有配置
    config = _load_user_injection_config()
    sections = config.get("sections", [])
    
    # 检查名称是否已存在
    if any(s.get("name") == name for s in sections):
        raise HTTPException(status_code=400, detail=f"section '{name}' 已存在")
    
    # 添加新section
    new_section = {
        "name": name,
        "content": content,
        "token_estimate": body.get("token_estimate", 0),
        "cache_break": body.get("cache_break", True),
        "cache_break_reason": body.get("cache_break_reason", "动态内容"),
        "enabled": body.get("enabled", True),
        "order": len(sections),
    }
    sections.append(new_section)
    
    # 更新配置
    config["sections"] = sections
    config["last_updated"] = datetime.now(timezone.utc).isoformat()
    
    # 保存配置
    _save_user_injection_config(config)
    
    return {"success": True, "section": new_section}


@router.delete("/user-injection/sections/{section_name}")
async def delete_user_injection_section(section_name: str):
    """删除用户消息注入section"""
    # 加载现有配置
    config = _load_user_injection_config()
    sections = config.get("sections", [])
    
    # 查找并删除section
    new_sections = [s for s in sections if s.get("name") != section_name]
    if len(new_sections) == len(sections):
        raise HTTPException(status_code=404, detail=f"未找到section '{section_name}'")
    
    # 更新配置
    config["sections"] = new_sections
    config["last_updated"] = datetime.now(timezone.utc).isoformat()
    
    # 保存配置
    _save_user_injection_config(config)
    
    return {"success": True, "message": f"已删除section '{section_name}'"}


# ============ Cron API ============


def _get_cron_scheduler(request: Request):
    sm = _get_session_manager(request)
    return sm.cron_scheduler


def _get_cron_job_manager(request: Request):
    sm = _get_session_manager(request)
    return sm.cron_job_manager


def _get_cron_instances(request: Request):
    scheduler = _get_cron_scheduler(request)
    job_mgr = _get_cron_job_manager(request)
    if not job_mgr:
        raise HTTPException(status_code=500, detail="Cron 系统未初始化")
    return scheduler, job_mgr


class CronScheduleRequest(BaseModel):
    kind: str = "once"  # "once" | "interval" | "cron"
    at: str | None = None
    every_minutes: int | None = None
    expr: str | None = None


class CreateCronJobRequest(BaseModel):
    name: str
    prompt: str
    schedule: CronScheduleRequest
    agent_type: str = "subagent"
    silent_on_empty: bool = True
    repeat: int | None = None


class UpdateCronJobRequest(BaseModel):
    name: str | None = None
    prompt: str | None = None
    schedule: CronScheduleRequest | None = None
    enabled: bool | None = None
    agent_type: str | None = None
    silent_on_empty: bool | None = None


@router.get("/cron/jobs")
async def list_cron_jobs(request: Request):
    """获取所有 cron job 列表"""
    try:
        _, job_mgr = _get_cron_instances(request)
        jobs = job_mgr.load_jobs()
        return {
            "jobs": [job.to_dict() for job in jobs],
            "total": len(jobs),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("获取 cron jobs 失败")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务日志")


@router.post("/cron/jobs")
async def create_cron_job(body: CreateCronJobRequest, request: Request):
    """创建新的 cron job"""
    try:
        if "agent_type" in body.model_fields_set:
            _validate_requested_agent_type(body.agent_type)
        _, job_mgr = _get_cron_instances(request)

        from src.cron.types import CronJob, CronSchedule

        schedule = CronSchedule(
            kind=body.schedule.kind,
            at=body.schedule.at,
            every_minutes=body.schedule.every_minutes,
            expr=body.schedule.expr,
        )
        new_job = CronJob(
            id=uuid.uuid4().hex[:8],
            name=body.name,
            prompt=body.prompt,
            schedule=schedule,
            agent_type=body.agent_type,
            silent_on_empty=body.silent_on_empty,
            repeat=body.repeat,
        )

        jobs = job_mgr.load_jobs()
        job_mgr.add_job(jobs, new_job)
        job_mgr.save_jobs(jobs)

        return {"success": True, "job": new_job.to_dict()}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("创建 cron job 失败")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务日志")


@router.post("/cron/jobs/{job_id}/run")
async def run_cron_job_now(job_id: str, request: Request):
    """立即执行指定 cron job"""
    try:
        scheduler, job_mgr = _get_cron_instances(request)

        jobs = job_mgr.load_jobs()
        job = next((j for j in jobs if j.id == job_id), None)
        if not job:
            raise HTTPException(status_code=404, detail=f"未找到 job: {job_id}")

        if scheduler is None:
            from src.cron.scheduler import trigger_job_now
            session_mgr = _get_session_manager(request)
            history_session_id = await trigger_job_now(session_mgr, job_mgr, job)
        else:
            session_mgr = scheduler._session_mgr
            history_session_id = await scheduler.run_job_now(job)
        job_mgr.save_jobs(jobs)
        if history_session_id:
            from src.cron.checkpoint_history import settle_cron_history
            await settle_cron_history(session_mgr, history_session_id)

        return {"success": True, "message": f"Job {job_id} 已触发执行"}
    except HTTPException:
        raise
    except turn_activity.RuntimeDraining as error:
        raise _runtime_draining_response(error) from error
    except Exception as e:
        logger.exception("执行 cron job 失败")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务日志")


@router.put("/cron/jobs/{job_id}")
async def update_cron_job(job_id: str, body: UpdateCronJobRequest, request: Request):
    """更新 cron job"""
    try:
        _, job_mgr = _get_cron_instances(request)

        jobs = job_mgr.load_jobs()
        job = next((j for j in jobs if j.id == job_id), None)
        if not job:
            raise HTTPException(status_code=404, detail=f"未找到 job: {job_id}")

        updates = body.model_dump(exclude_unset=True)
        if "agent_type" in updates:
            _validate_requested_agent_type(updates["agent_type"])

        if "name" in updates:
            job.name = updates["name"]
        if "prompt" in updates:
            job.prompt = updates["prompt"]
        if "enabled" in updates:
            job.enabled = updates["enabled"]
        if "agent_type" in updates:
            job.agent_type = updates["agent_type"]
        if "silent_on_empty" in updates:
            job.silent_on_empty = updates["silent_on_empty"]
        if "schedule" in updates:
            sched = updates["schedule"]
            job.schedule.kind = sched.get("kind", job.schedule.kind)
            job.schedule.at = sched.get("at", job.schedule.at)
            job.schedule.every_minutes = sched.get("every_minutes", job.schedule.every_minutes)
            job.schedule.expr = sched.get("expr", job.schedule.expr)
            # 重新计算 next_run_at
            from datetime import datetime as dt, timezone as tz
            next_dt = job_mgr._compute_next_run(job, base=dt.now(tz))
            if next_dt:
                period_seconds = job_mgr._get_period_seconds(job)
                next_dt = job_mgr._apply_jitter(job, next_dt, period_seconds)
                job.next_run_at = next_dt.isoformat()
            else:
                job.next_run_at = None

        job_mgr.save_jobs(jobs)
        return {"success": True, "job": job.to_dict()}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("更新 cron job 失败")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务日志")


@router.delete("/cron/jobs/{job_id}")
async def delete_cron_job(job_id: str, request: Request):
    """删除 cron job"""
    try:
        _, job_mgr = _get_cron_instances(request)

        jobs = job_mgr.load_jobs()
        job = next((j for j in jobs if j.id == job_id), None)
        if not job:
            raise HTTPException(status_code=404, detail=f"未找到 job: {job_id}")

        jobs.remove(job)
        job_mgr.save_jobs(jobs)

        return {"success": True, "message": f"Job {job_id} 已删除"}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("删除 cron job 失败")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务日志")


@router.get("/cron/status")
async def get_cron_status(request: Request):
    """获取 cron 调度器状态"""
    try:
        scheduler, job_mgr = _get_cron_instances(request)
        if scheduler is None:
            from src.cron.scheduler import stopped_scheduler_status
            return stopped_scheduler_status(job_mgr)
        return scheduler.get_status()
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("获取 cron 状态失败")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务日志")


@router.get("/cron/output/{job_id}")
async def get_cron_output(job_id: str, request: Request, filename: str | None = None):
    """获取 cron job 输出文件列表或文件内容"""
    try:
        _, job_mgr = _get_cron_instances(request)

        if filename:
            content = job_mgr.read_output(job_id, filename)
            if content is None:
                raise HTTPException(status_code=404, detail=f"文件不存在: {filename}")
            return {"job_id": job_id, "filename": filename, "content": content}
        else:
            files = job_mgr.get_output(job_id)
            return {"job_id": job_id, "files": files, "total": len(files)}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("获取 cron 输出失败")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务日志")
