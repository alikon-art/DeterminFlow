"""
Job CRUD + JSON 持久化
"""
import json
import hashlib
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

from croniter import croniter

from src.config import DATA_DIR
from src.cron.types import CronJob

logger = logging.getLogger(__name__)

# 持久化目录
CRON_DIR = DATA_DIR / "cron"
CRON_OUTPUT_DIR = CRON_DIR / "output"
JOBS_FILE = CRON_DIR / "jobs.json"


def _ensure_dirs():
    CRON_DIR.mkdir(parents=True, exist_ok=True)
    CRON_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 模块加载时初始化一次目录，后续调用 _ensure_dirs 仍是幂等的但 syscalls 减少
_ensure_dirs()


class _JobSnapshot(list):
    """List-compatible source revision retained even for an empty jobs file."""

    storage_revision: int = 0


class CronJobManager:
    """定时任务管理器：CRUD + 持久化 + 调度计算"""

    def load_jobs(self) -> list[CronJob]:
        """从 JSON 文件加载所有 job"""
        _ensure_dirs()
        if not JOBS_FILE.exists():
            self._loaded_storage_revision = 0
            return _JobSnapshot()
        try:
            with open(JOBS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            from src.session_index.journal import storage_revision
            revision = storage_revision(data)
            jobs = _JobSnapshot(CronJob.from_dict(d) for d in data.get("jobs", []))
            jobs.storage_revision = revision
            self._loaded_storage_revision = revision
            for job in jobs:
                job._storage_revision = revision
            logger.debug(f"已加载 {len(jobs)} 个定时任务")
            return jobs
        except (json.JSONDecodeError, IOError) as e:
            logger.error(f"加载定时任务失败: {e}")
            return []

    def save_jobs(self, jobs: list[CronJob]) -> None:
        """Persist the complete source and its real result-receipt holders."""
        from src.session_index.journal import PendingJournal, maintenance_lock

        data_dir = JOBS_FILE.parent.parent
        with maintenance_lock(data_dir), PendingJournal(data_dir).source_lock(JOBS_FILE):
            self._save_jobs_locked(jobs)

    def _save_jobs_locked(self, jobs: list[CronJob]) -> None:
        from src.session_index.sync import persist_source

        _ensure_dirs()
        revisions = {job._storage_revision for job in jobs if hasattr(job, "_storage_revision")}
        if len(revisions) > 1:
            raise OSError("Cron jobs came from different source revisions")
        revision = getattr(jobs, "storage_revision", next(iter(revisions),
                           getattr(self, "_loaded_storage_revision", 0)))
        staged = [job for job in jobs if hasattr(job, "_receipt_expected_before")]
        if staged:
            current = {job.id: job for job in self.load_jobs()}
            for job in staged:
                stored = current.get(job.id)
                before = job._receipt_expected_before
                same = stored is not None and stored.last_result_receipt == job.last_result_receipt
                unchanged = (stored is not None and stored.last_result_receipt == before["receipt"]
                             and stored.completed == before["completed"] and stored.last_run_at == before["last_run_at"])
                if not (same or unchanged):
                    from src.cron.checkpoint_history import CronResultReceiptConflict
                    requested = (job.last_result_receipt or {}).get("session_id", "unknown")
                    receipt = stored.last_result_receipt if stored is not None else None
                    latest = receipt.get("session_id", "unknown") if isinstance(receipt, dict) else "unknown"
                    logger.warning("Cron 结果接收冲突 | job_id=%s | session_id=%s | current_session_id=%s", job.id, requested, latest)
                    raise CronResultReceiptConflict("定时任务结果已更新，拒绝覆盖后续运行")
            # This save replaces the whole existing jobs file. A different
            # Job may have received a result while this tick awaited its own
            # model; preserve that receipt even if the Job was not due here.
            incoming = {job.id: job for job in jobs}
            staged_ids = {job.id for job in staged}
            for job_id in (current.keys() | incoming.keys()) - staged_ids:
                old = incoming.get(job_id)
                stored = current.get(job_id)
                requested = old.last_result_receipt if old is not None else None
                latest = stored.last_result_receipt if stored is not None else None
                if requested != latest:
                    from src.cron.checkpoint_history import CronResultReceiptConflict
                    logger.warning("Cron 结果接收冲突 | job_id=%s | session_id=%s | current_session_id=%s", job_id,
                        (requested or {}).get("session_id", "unknown"), (latest or {}).get("session_id", "unknown"))
                    raise CronResultReceiptConflict("其他定时任务已有接收结果，拒绝覆盖")
        data = {
            "version": "1.0",
            "storage_revision": revision,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "jobs": [job.to_dict() for job in jobs],
        }
        try:
            persist_source("cron", JOBS_FILE, data, data_dir=JOBS_FILE.parent.parent)
        finally:
            self._loaded_storage_revision = data["storage_revision"]
            if isinstance(jobs, _JobSnapshot):
                jobs.storage_revision = data["storage_revision"]
            for job in jobs:
                job._storage_revision = data["storage_revision"]

    def get_due_jobs(self, jobs: list[CronJob]) -> tuple[list[CronJob], list[CronJob]]:
        """找出所有到期的 enabled jobs（next_run_at <= now()）。

        对于 overdue 的 job，计算宽限期：
        - grace_seconds = min(max(period_seconds/2, 120), 7200)
        - 如果 now - next_run_at > grace_seconds，快进到下一个未来时间而非追赶执行

        Returns:
            (due_jobs, skipped_jobs): due_jobs 为到期待执行列表，
            skipped_jobs 为因 grace period 被快进的 job 列表（next_run_at 已更新）。
            调用方需持久化 skipped_jobs 的 next_run_at 变更。
        """
        now = datetime.now(timezone.utc)
        due: list[CronJob] = []
        skipped: list[CronJob] = []

        for job in jobs:
            if not job.enabled or not job.next_run_at:
                continue

            try:
                next_run = datetime.fromisoformat(job.next_run_at)
            except (ValueError, TypeError):
                logger.warning(f"Job {job.id} next_run_at 解析失败: {job.next_run_at!r}")
                continue

            if next_run <= now:
                # 检查是否 overdue 到需要快进
                period_seconds = self._get_period_seconds(job)
                if period_seconds > 0:
                    grace = min(max(period_seconds / 2, 120), 7200)
                    if (now - next_run).total_seconds() > grace:
                        # 快进到下一个未来时间
                        new_next = self._compute_next_run(job, base=now)
                        if new_next:
                            job.next_run_at = new_next
                            skipped.append(job)
                            logger.info(
                                f"Job {job.id} overdue (grace={grace:.0f}s), "
                                f"快进到 {new_next}"
                            )
                        continue

                due.append(job)

        return due, skipped

    def _get_period_seconds(self, job: CronJob) -> float:
        """估算 job 的周期（秒），用于 grace window 计算"""
        sched = job.schedule
        if sched.kind == "interval" and sched.every_minutes:
            return sched.every_minutes * 60
        if sched.kind == "cron" and sched.expr:
            # 粗略估算：计算两次触发之间的间隔
            try:
                base = datetime.now(timezone.utc)
                cron = croniter(sched.expr, base)
                t1 = cron.get_next(datetime)
                t2 = cron.get_next(datetime)
                diff = (t2 - t1).total_seconds()
                if diff > 0:
                    return diff
            except (KeyError, ValueError, TypeError) as e:
                logger.warning(f"cron 表达式周期估算失败: {sched.expr!r} — {e}")
            return 3600  # 默认 1 小时
        # once: 没有 period，grace 使用最小值 120
        return 0

    def compute_next_run(self, job: CronJob, base: datetime | None = None) -> str | None:
        """计算 job 的下次运行时间，返回 ISO 格式字符串。

        包含 jitter 逻辑：用 hash(job.id) % int(period * 0.1) 作为确定性偏移（最多 10% 周期，最多 60 秒）
        """
        next_dt = self._compute_next_run(job, base=base)
        if next_dt is None:
            return None
        return next_dt.isoformat()

    def _compute_next_run(self, job: CronJob, base: datetime | None = None) -> datetime | None:
        """计算下次运行时间（不带 jitter），返回 datetime 或 None"""
        sched = job.schedule
        now = base or datetime.now(timezone.utc)

        if sched.kind == "once":
            if sched.at:
                try:
                    at_dt = datetime.fromisoformat(sched.at)
                except (ValueError, TypeError):
                    return None
                # 已过期的 once job 不再调度
                if at_dt <= now:
                    return None
                return at_dt
            return None

        if sched.kind == "interval":
            if sched.every_minutes is None:
                return None
            last = now
            if job.last_run_at:
                try:
                    last = datetime.fromisoformat(job.last_run_at)
                except (ValueError, TypeError):
                    # last_run_at 解析失败时，优先使用 next_run_at（保留执行历史），
                    # 再回退到 now（避免 job 几乎立即执行）
                    if job.next_run_at:
                        try:
                            last = datetime.fromisoformat(job.next_run_at)
                            logger.warning(
                                f"Job {job.id} last_run_at 解析失败: {job.last_run_at!r}，"
                                f"使用 next_run_at 作为基准"
                            )
                        except (ValueError, TypeError):
                            logger.warning(
                                f"Job {job.id} last_run_at 解析失败: {job.last_run_at!r}，"
                                f"next_run_at 也解析失败，使用当前时间作为基准"
                            )
                    else:
                        logger.warning(
                            f"Job {job.id} last_run_at 解析失败: {job.last_run_at!r}，"
                            f"使用当前时间作为基准"
                        )
            return last + timedelta(minutes=sched.every_minutes)

        if sched.kind == "cron":
            if not sched.expr:
                return None
            try:
                cron = croniter(sched.expr, now)
                return cron.get_next(datetime)
            except (KeyError, ValueError) as e:
                logger.warning(f"Job {job.id} cron 表达式解析失败: {e}")
                return None

        return None

    def _apply_jitter(self, job: CronJob, next_dt: datetime, period_seconds: float) -> datetime:
        """对下次运行时间应用确定性 jitter 偏移"""
        if period_seconds <= 0:
            return next_dt
        max_jitter = min(int(period_seconds * 0.1), 60)
        if max_jitter <= 0:
            return next_dt
        # 确定性偏移：基于 job.id 的 hash
        seed = int(hashlib.md5(job.id.encode()).hexdigest(), 16) % max_jitter
        return next_dt + timedelta(seconds=seed)

    def mark_job_run(
        self,
        job: CronJob,
        status: str,
        output: str = "",
        *,
        completed_at: datetime | None = None,
        result_receipt: dict | None = None,
    ) -> bool:
        """标记 job 执行完成，更新 last_run_at 和 last_status，计算 next_run_at。

        - 保存输出到 data/cron/output/{job_id}/{timestamp}.md
        - once 类型完成后 disable
        - repeat 达到上限后 disable
        """
        now = completed_at or datetime.now(timezone.utc)
        now_iso = now.isoformat()

        job.last_result_receipt = dict(result_receipt) if result_receipt is not None else None
        job.last_run_at = now_iso
        job.last_status = status
        job.completed += 1

        # 处理 once 类型
        if job.schedule.kind == "once":
            job.enabled = False
            job.next_run_at = None
        else:
            # 计算下次运行时间
            next_dt = self._compute_next_run(job, base=now)
            if next_dt:
                period_seconds = self._get_period_seconds(job)
                next_dt = self._apply_jitter(job, next_dt, period_seconds)
                job.next_run_at = next_dt.isoformat()
            else:
                job.next_run_at = None

        # 处理 repeat 限制
        if job.repeat is not None and job.completed >= job.repeat:
            job.enabled = False
            job.next_run_at = None
            logger.info(f"Job {job.id} 已完成 {job.completed}/{job.repeat} 次，自动禁用")

        # 保存输出到文件
        if output:
            return self._save_output(job.id, now, output)
        return True

    def output_matches(self, job_id: str, timestamp: datetime, output: str) -> bool:
        path = CRON_OUTPUT_DIR / job_id / (timestamp.strftime("%Y%m%d_%H%M%S") + ".md")
        try:
            return path.read_text(encoding="utf-8") == output
        except (OSError, UnicodeError):
            return False

    def _save_output(self, job_id: str, timestamp: datetime, output: str) -> bool:
        """保存 job 执行输出到 data/cron/output/{job_id}/{timestamp}.md"""
        _ensure_dirs()
        out_dir = CRON_OUTPUT_DIR / job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        filename = timestamp.strftime("%Y%m%d_%H%M%S") + ".md"
        filepath = out_dir / filename
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(output)
            logger.debug(f"Job {job_id} 输出已保存到 {filepath}")
            return True
        except IOError as e:
            logger.error(f"保存 Job {job_id} 输出失败: {e}")
            return False

    def get_output(self, job_id: str, limit: int = 20) -> list[dict]:
        """获取 job 的历史输出文件列表"""
        _ensure_dirs()
        out_dir = CRON_OUTPUT_DIR / job_id
        if not out_dir.exists():
            return []
        files = sorted(out_dir.glob("*.md"), reverse=True)
        results = []
        for f in files[:limit]:
            stat = f.stat()
            results.append({
                "filename": f.name,
                "size": stat.st_size,
                "created_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            })
        return results

    def read_output(self, job_id: str, filename: str) -> str | None:
        """读取单个 job 输出文件内容"""
        _ensure_dirs()
        filepath = CRON_OUTPUT_DIR / job_id / filename
        # 安全校验：只允许访问 CRON_OUTPUT_DIR 内的文件
        try:
            resolved = filepath.resolve()
            if not resolved.is_relative_to(CRON_OUTPUT_DIR.resolve()):
                return None
        except Exception:
            return None
        if not filepath.exists():
            return None
        try:
            return filepath.read_text(encoding="utf-8")
        except IOError:
            return None

    def add_job(self, jobs: list[CronJob], job: CronJob) -> None:
        """添加新 job 到列表，计算首次运行时间"""
        now = datetime.now(timezone.utc)
        if job.schedule.kind == "once" and job.schedule.at:
            # once job: next_run_at = at
            job.next_run_at = job.schedule.at
            # 若指定时间已过期，警告并禁用
            try:
                at_dt = datetime.fromisoformat(job.schedule.at)
                if at_dt.tzinfo is None:
                    at_dt = at_dt.replace(tzinfo=timezone.utc)
                if at_dt < now:
                    logger.warning(
                        f"once job '{job.name}' scheduled_at={job.schedule.at} 已过期，"
                        f"将不会自动触发（可手动 enabled=True 后通过 run 立即执行）"
                    )
                    job.enabled = False
            except (ValueError, TypeError):
                pass
        else:
            next_dt = self._compute_next_run(job, base=now)
            if next_dt:
                period_seconds = self._get_period_seconds(job)
                next_dt = self._apply_jitter(job, next_dt, period_seconds)
                job.next_run_at = next_dt.isoformat()
        jobs.append(job)
