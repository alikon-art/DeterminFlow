"""Existing Cron result handoff, keyed by the native Session and turn."""
from __future__ import annotations

from datetime import datetime, timezone
import logging

logger = logging.getLogger(__name__)

from src.agent.session_checkpoint import CheckpointNotResumable


class CronResultReceiptConflict(CheckpointNotResumable):
    code = "cron_result_receipt_conflict"
    status_code = 409


def source_for(session):
    source = (getattr(session, "session_checkpoint", None) or {}).get("cron_source")
    if (not isinstance(source, dict) or source.get("session_id") != session.session_id
            or not isinstance(source.get("job_id"), str) or not source["job_id"]):
        raise CronResultReceiptConflict("定时任务来源无法验证")
    return source


def result_key(session):
    source = source_for(session)
    turn = source.get("turn_id") or source.get("result_turn_id")
    if turn is None:
        from src.agent.checkpoint_native_turns import turn_recipient
        if turn_recipient(session)["kind"] == "cron":
            turn = (session.session_checkpoint or {}).get("turn_id")
    if not isinstance(turn, str) or not turn:
        raise CronResultReceiptConflict("定时任务轮次无法验证")
    return {"session_id": session.session_id, "turn_id": turn}


async def cron_snapshot(session):
    from src.agent.checkpoint_native_turns import read_native_turn
    return await read_native_turn(session, result_key(session)["turn_id"], kind="cron")


def cron_turn_complete(session, snapshot):
    from src.agent.checkpoint_native_turns import native_graph_complete
    from src.agent.checkpoint_turns import native_turn_complete
    if result_key(session)["turn_id"] == (session.session_checkpoint or {}).get("turn_id"):
        return native_turn_complete(session, snapshot)
    return native_graph_complete(snapshot)


async def prepare_cron_result(session, job, status):
    """Freeze the first *completion* handoff before writing either recipient file."""
    source = source_for(session)
    if source["job_id"] != job.id:
        raise CronResultReceiptConflict("定时任务来源不匹配")
    key = result_key(session)
    source.setdefault("turn_id", key["turn_id"])
    if "result_completed_at" not in source:
        source.update(result_completed_at=datetime.now(timezone.utc).isoformat(),
                      result_turn_id=key["turn_id"], result_status=status)
    # A previous failed write may have left the frozen fields only in memory.
    # Reconfirm them before every recipient mutation.
    await session.async_save(force=True, strict=True)
    if source.get("result_turn_id") != key["turn_id"]:
        raise CronResultReceiptConflict("定时任务交接轮次不匹配")
    return source


def assert_no_later_run(manager, session):
    source = source_for(session)
    for other in manager.sessions.values():
        if other.session_id == session.session_id or other.created_at <= session.created_at:
            continue
        candidate = (getattr(other, "session_checkpoint", None) or {}).get("cron_source") or getattr(other, "_checkpoint_cron_source", None) or {}
        if candidate.get("job_id") != source["job_id"]:
            continue
        from src.agent.checkpoint_turns import result_saved
        task = manager._sub_tasks.get(other.session_id)
        if other.invocation_active or (task is not None and not task.done()) or (other.session_checkpoint and not result_saved(other)):
            logger.warning("Cron 结果接收冲突 | job_id=%s | session_id=%s | current_session_id=%s", source["job_id"], session.session_id, other.session_id)
            raise CronResultReceiptConflict("定时任务已有后续运行，拒绝覆盖结果")


def receive_cron_result(job_manager, job, session, output):
    """Stage one result on the existing Job; the existing caller saves jobs.json."""
    source, key = source_for(session), result_key(session)
    completed_at = datetime.fromisoformat(source["result_completed_at"])
    if completed_at.tzinfo is None or source.get("result_turn_id") != key["turn_id"]:
        raise CronResultReceiptConflict("定时任务交接时间或轮次无法验证")
    duplicate = (job.last_result_receipt == key
                 and job.completed == source.get("before_completed", -1) + 1
                 and job.last_run_at == source["result_completed_at"])
    if not duplicate:
        if (job.id != source["job_id"] or type(source.get("before_completed")) is not int
                or job.completed != source["before_completed"]
                or job.last_run_at != source.get("before_last_run_at")
                or job.last_result_receipt != source.get("before_result_receipt")):
            receipt = job.last_result_receipt
            current = receipt.get("session_id", "unknown") if isinstance(receipt, dict) else "unknown"
            logger.warning("Cron 结果接收冲突 | job_id=%s | session_id=%s | current_session_id=%s", job.id, session.session_id, current)
            raise CronResultReceiptConflict("定时任务已有后续运行，拒绝覆盖结果")
        # Preserve existing Cron scheduling on an output-write failure: the
        # completed attempt advances exactly once; only output/ack are retried.
        job._receipt_expected_before = {"receipt": source.get("before_result_receipt"),
                                        "completed": source["before_completed"], "last_run_at": source.get("before_last_run_at")}
        job_manager.mark_job_run(job, source["result_status"], "",
                                 completed_at=completed_at, result_receipt=key)
    if output and not job_manager.output_matches(job.id, completed_at, output):
        if not job_manager._save_output(job.id, completed_at, output):
            source["published"] = False
            return "output_failed"
    source["published"] = True
    if duplicate:
        logger.info("Cron 结果已接收 | job_id=%s | session_id=%s | turn_id=%s", job.id, session.session_id, key["turn_id"])
    return "already_received" if duplicate else "received"



async def settle_cron_history(session_manager, session_id):
    """Called only after the existing jobs.json save returned successfully."""
    if not session_id:
        return
    session = session_manager.get_session(session_id)
    if session is None:
        return
    reference = (getattr(session, "session_checkpoint", None) or {}).get("cron_source")
    if not isinstance(reference, dict) or reference.get("published") is not True:
        return
    owner = session_manager._sub_tasks.get(session_id)
    if session.invocation_active or (owner is not None and not owner.done()):
        return
    turn = result_key(session)["turn_id"]
    reference["settled"] = True
    from src.agent.checkpoint_turns import acknowledge_turn_result
    # Job/output persistence already succeeded; a Session confirmation failure
    # leaves native data, and must not turn that success into an outer retry.
    if turn == (session.session_checkpoint or {}).get("turn_id"):
        await acknowledge_turn_result(session, strict=False, expected_turn_id=turn)
    else:
        try:
            snapshot = await cron_snapshot(session)
            if not cron_turn_complete(session, snapshot):
                return
            await session.async_save(force=True, strict=True)
            from src.agent.checkpoint_storage import require_checkpoint_available
            saver = await require_checkpoint_available()
            await saver.adelete_thread(f"{session_id}:{turn}")
        except Exception:
            logger.debug("Cron 历史轮次确认未完成，保留原生检查点 | session_id=%s | turn_id=%s", session_id, turn)


async def redeliver_cron_result(manager, session):
    """Explicit SID continuation; never scan jobs or schedule a new run."""
    job_manager = getattr(manager, "_cron_job_manager", None)
    if job_manager is None:
        raise CronResultReceiptConflict("缺少原定时任务结果接收入口")
    async with session._invoke_lock:
        source = source_for(session)
        jobs = job_manager.load_jobs()
        job = next((job for job in jobs if job.id == source["job_id"]), None)
        if job is None:
            raise CronResultReceiptConflict("原定时任务已不存在")
        snapshot = await cron_snapshot(session)
        if (snapshot is None and job.last_result_receipt == result_key(session)
                and job.completed == source.get("before_completed", -1) + 1
                and job.last_run_at == source.get("result_completed_at")
                and source.get("result_turn_id") == result_key(session)["turn_id"]):
            logger.info("Cron 结果已接收 | job_id=%s | session_id=%s | turn_id=%s", job.id, session.session_id, result_key(session)["turn_id"])
            source.update(published=True, settled=True)
            try:
                await session.async_save(force=True, strict=True)
            except Exception:
                logger.debug("Cron 已接收结果的 Session 确认保存失败，保留原生检查点 | session_id=%s", session.session_id)
            return {"status": "already_received", "message": "已接收", "session_id": session.session_id,
                    "turn_id": result_key(session)["turn_id"], "reply": ""}
        if snapshot is None:
            receipt = job.last_result_receipt
            current = receipt.get("session_id", "unknown") if isinstance(receipt, dict) else "unknown"
            logger.warning("Cron 结果接收冲突 | job_id=%s | session_id=%s | current_session_id=%s", job.id, session.session_id, current)
            raise CronResultReceiptConflict("定时任务原轮次不可读取，拒绝覆盖结果")
        if not cron_turn_complete(session, snapshot):
            raise CronResultReceiptConflict("定时任务仍有未完成执行")
        from src.agent.checkpoint_native_turns import snapshot_output
        output = snapshot_output(snapshot)
        status = source.get("result_status")
        if not status:
            status = "silent" if not output.strip() or (job.silent_on_empty and output.strip().upper() == "[SILENT]") else "success"
        await prepare_cron_result(session, job, status)
        # Refresh after awaits. The following file read, identity check, output
        # write and jobs save are one non-yielding existing-owner operation.
        jobs = job_manager.load_jobs()
        job = next((job for job in jobs if job.id == source["job_id"]), None)
        if job is None:
            raise CronResultReceiptConflict("原定时任务已不存在")
        assert_no_later_run(manager, session)
        received = receive_cron_result(job_manager, job, session, output)
        if received == "output_failed":
            raise RuntimeError("定时任务结果文件保存失败")
        if received != "already_received":
            job_manager.save_jobs(jobs)
        source["published"] = True
        await settle_cron_history(manager, session.session_id)
        return {"status": "already_received" if received == "already_received" else "received",
                "message": "已接收", "session_id": session.session_id, "turn_id": result_key(session)["turn_id"], "reply": output}
