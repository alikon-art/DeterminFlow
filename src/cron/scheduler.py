"""
定时任务调度器 — 后台 tick loop，每分钟检查并执行到期 job
"""
import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from src.agent.turn_activity import RuntimeDraining, user_turn
from src.cron.runner import run_job

if TYPE_CHECKING:
    from src.agent.session_manager import SessionManager
    from src.cron.jobs import CronJobManager

logger = logging.getLogger(__name__)


def status_from_jobs(jobs, *, running: bool) -> dict:
    """组装与 CronScheduler.get_status 相同的状态字段。"""
    now_iso = datetime.now(timezone.utc).isoformat()
    due_count = len([
        job for job in jobs
        if job.enabled and job.next_run_at and job.next_run_at <= now_iso
    ])
    return {
        "running": running,
        "total_jobs": len(jobs),
        "enabled_jobs": sum(1 for job in jobs if job.enabled),
        "due_jobs": due_count,
    }


def stopped_scheduler_status(job_manager) -> dict:
    """调度器未创建时的状态。running 固定为 False，任务数量仍从存储读取。"""
    return status_from_jobs(job_manager.load_jobs(), running=False)


async def trigger_job_now(session_mgr, job_mgr, job) -> str | None:
    """立即执行一次 job。不要求后台调度循环已经启动。"""
    with user_turn():
        logger.info(f"执行 Job: {job.id} ({job.name})")
        return await run_job(session_mgr, job_mgr, job)


class CronScheduler:
    """定时任务调度器。

    通过后台 asyncio task 驱动 tick loop，每分钟检查一次是否
    有到期的 job，有则异步执行。单个 job 失败不影响其他 job。
    """

    def __init__(self, session_manager: "SessionManager", job_manager: "CronJobManager"):
        self._session_mgr = session_manager
        self._job_mgr = job_manager
        self._task: asyncio.Task | None = None
        self._stop_event = asyncio.Event()
        self._jobs_cache: list | None = None
        self._jobs_cache_ts: float = 0.0

    async def start(self) -> None:
        """启动后台 tick loop"""
        if self._task and not self._task.done():
            logger.warning("CronScheduler 已在运行")
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="cron-scheduler")
        logger.info("CronScheduler 已启动")

    async def stop(self) -> None:
        """停止后台 tick loop"""
        self._stop_event.set()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None
        logger.info("CronScheduler 已停止")

    async def _run_loop(self) -> None:
        """后台循环：每 60 秒执行一次 tick"""
        logger.info("CronScheduler 循环开始运行")
        while not self._stop_event.is_set():
            try:
                await self._tick()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("cron tick 异常")
            # 等待 60 秒，但响应 stop_event
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=60,
                )
                break  # stop_event 被触发
            except asyncio.TimeoutError:
                pass  # 正常超时，继续下一轮

    async def _tick(self) -> None:
        """单次 tick：加载 jobs，找出到期的，逐个执行"""
        jobs = self._job_mgr.load_jobs()
        if not jobs:
            return

        due, skipped = self._job_mgr.get_due_jobs(jobs)
        if not due:
            return

        logger.info(f"tick: {len(due)} 个到期 job")

        history_sessions = []
        for job in due:
            try:
                history_sessions.append(await self._run_job(job))
            except RuntimeDraining:
                # 任务保持到期状态：排空结束后按既有宽限期规则补跑或快进。
                logger.info("运行时正在排空，本轮不触发定时任务 | job_id=%s", job.id)
                break
            except Exception as error:
                if getattr(error, "code", None) == "cron_result_receipt_conflict":
                    logger.warning("Job 结果接收冲突，保留原生结果 | job_id=%s", job.id)
                else:
                    logger.exception(f"Job {job.id} 执行失败")

        # 循环结束后统一持久化，避免多次重复序列化+磁盘写入
        try:
            self._job_mgr.save_jobs(jobs)
            from src.cron.checkpoint_history import settle_cron_history
            for session_id in history_sessions:
                await settle_cron_history(self._session_mgr, session_id)
            self._jobs_cache = None  # 失效缓存，下次 get_status 重新读取
        except Exception as error:
            if getattr(error, "code", None) == "cron_result_receipt_conflict":
                logger.warning("jobs 保存被拒，本 tick 的结果尚未确认 | session_ids=%s", history_sessions)
            else:
                logger.exception("保存 jobs 失败，本 tick 的结果尚未确认")

    async def _run_job(self, job) -> str | None:
        """执行单个 job（委托给 runner）"""
        return await trigger_job_now(self._session_mgr, self._job_mgr, job)

    async def run_job_now(self, job) -> str | None:
        """立即触发一次 job 执行（外部调用）。

        注意：不修改 job.next_run_at，避免对外部调用者产生副作用。
        run_job() 内部的 mark_job_run() 会自动更新调度状态。
        """
        return await self._run_job(job)

    def get_status(self) -> dict:
        """返回调度器状态快照（使用 30s TTL 缓存避免频繁磁盘读取）"""
        now_mono = time.monotonic()
        if self._jobs_cache is None or (now_mono - self._jobs_cache_ts) > 30:
            self._jobs_cache = self._job_mgr.load_jobs()
            self._jobs_cache_ts = now_mono
        running = self._task is not None and not self._task.done()
        return status_from_jobs(self._jobs_cache, running=running)
