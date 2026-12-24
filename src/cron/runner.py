"""
Job 执行器 — 通过创建 Sub Session 执行定时任务
"""
import asyncio
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.agent.session_manager import SessionManager
    from src.cron.jobs import CronJobManager
    from src.cron.types import CronJob

logger = logging.getLogger(__name__)

CRON_CONTEXT = (
    "[IMPORTANT] You are running as a scheduled cron job. "
    "There is no user present — execute the task fully and autonomously. "
    "Do not ask questions or wait for follow-up. "
    "If there is genuinely nothing new to report, respond with exactly "
    "\"[SILENT]\" (nothing else) to suppress output. "
    "Never combine [SILENT] with other content."
)


def _is_silent(text: str) -> bool:
    """检测回复是否为 [SILENT]（忽略空白和大小写）"""
    return text.strip().upper() == "[SILENT]"


async def run_job(
    session_mgr: "SessionManager",
    job_mgr: "CronJobManager",
    job: "CronJob",
) -> str | None:
    """执行单个定时任务。

    流程：
    1. 构建 cron context prompt，注入到 system prompt 末尾
    2. 通过 session_mgr.create_sub_session() 创建子会话
    3. 等待 session 完成
    4. [SILENT] 检测
    5. mark_job_run 记录结果
    """
    # 构建 cron context（注入到 sub agent 的 system prompt 末尾）
    cron_context = CRON_CONTEXT
    session_id = None
    result_handoff_started = False
    original_snapshot = None

    def mark_job_run(current_job, status, output):
        published = job_mgr.mark_job_run(current_job, status, output)
        session = session_mgr.get_session(session_id) if session_id else None
        reference = (getattr(session, "session_checkpoint", None) or {}).get("cron_source")
        if isinstance(reference, dict) and reference.get("job_id") == current_job.id:
            # Existing output persistence reports completion; jobs.json is
            # still the caller's boundary. An absent/old proof stays closed.
            reference["published"] = published is True
        return published

    try:
        # 每次执行使用独立会话，模型和目录不从交互会话继承。
        result = await session_mgr.create_sub_session(
            task_description=job.prompt,
            custom_prompt=cron_context,
            agent_type=job.agent_type,
            parent_id=None,
            model_override=job.model_override,
            checkpoint_kind="cron",
            checkpoint_source_job_id=job.id,
            checkpoint_source_job_state={"before_completed": getattr(job, "completed", 0),
                "before_last_run_at": getattr(job, "last_run_at", None),
                "before_result_receipt": getattr(job, "last_result_receipt", None)},
        )

        if not result.get("success"):
            error_msg = result.get("message", "未知错误")
            logger.error(f"Job {job.id} 子会话创建失败: {error_msg}")
            mark_job_run(job, "error", f"子会话创建失败: {error_msg}")
            return session_id

        session_id = result.get("session_id")
        if not session_id:
            logger.error(f"Job {job.id} 子会话创建成功但返回结果缺少 session_id: {result}")
            mark_job_run(job, "error", "子会话创建成功但返回结果缺少 session_id")
            return session_id
        logger.info(f"Job {job.id} 子会话 {session_id} 已创建，等待执行完成...")

        # 等待子会话完成（polling 方式检查状态）
        max_wait = job.max_turns * 60  # 粗略超时：每轮最多 60 秒
        waited = 0
        poll_interval = 2  # 每 2 秒检查一次
        timed_out = False

        while waited < max_wait:
            session = session_mgr.get_session(session_id)
            if session is None:
                logger.warning(f"Job {job.id} 子会话 {session_id} 已消失")
                mark_job_run(job, "error", f"子会话 {session_id} 已消失")
                return session_id

            # A bound Workflow may mark the Session completed while its
            # caller is still producing the final model reply. The existing
            # sub-task owns that invocation and its final save request.
            task = session_mgr._sub_tasks.get(session_id)
            from src.agent.session_checkpoint import checkpoint_enabled
            if checkpoint_enabled(session) and (session.session_checkpoint or {}).get("cron_source", {}).get("turn_id"):
                from src.cron.checkpoint_history import cron_snapshot, cron_turn_complete
                original_snapshot = await cron_snapshot(session)
                if cron_turn_complete(session, original_snapshot) and (task is None or task.done()):
                    if task is not None and not task.cancelled():
                        task.result()
                    break
            if session.status in ("completed", "error") and (task is None or task.done()):
                if task is not None and not task.cancelled():
                    task.result()  # Do not hide a failure during final cleanup.
                break

            await asyncio.sleep(poll_interval)
            waited += poll_interval
        else:
            # while 循环正常结束（未 break），说明超时
            timed_out = True

        # 获取最终 session 状态
        session = session_mgr.get_session(session_id)
        if session is None:
            mark_job_run(job, "error", f"子会话 {session_id} 最终已消失")
            return session_id

        # 超时处理：尝试取消仍在运行的会话
        if timed_out:
            logger.warning(f"Job {job.id} 子会话 {session_id} 超时 ({max_wait}s)，尝试终止")
            try:
                from src.agent.session_checkpoint import checkpoint_enabled
                if checkpoint_enabled(session):
                    from src.agent.session_stop import settle_checkpoint_cleanup

                    async def stop_and_drain():
                        await session.stop_checkpoint(reason="cron_timeout")
                        await session.wait_invocation_complete()
                        owner = session_mgr._sub_tasks.get(session_id)
                        if owner is not None:
                            await asyncio.gather(owner, return_exceptions=True)

                    await settle_checkpoint_cleanup(stop_and_drain())
                else:
                    await session.abort()
            except Exception as abort_err:
                logger.error(f"Job {job.id} 超时终止子会话失败: {abort_err}")
            mark_job_run(job, "timeout", f"子会话 {session_id} 执行超时 ({max_wait}s)")
            return session_id

        if session.status == "error" and not (original_snapshot is not None and cron_turn_complete(session, original_snapshot)):
            error_output = f"子会话 {session_id} 执行失败 (status=error)"
            # 尝试获取最后的消息作为上下文
            last_msg = session.get_last_assistant_message()
            if last_msg:
                error_output += f"\n\nLast message:\n{last_msg[:2000]}"
            mark_job_run(job, "error", error_output)
            logger.warning(f"Job {job.id} 子会话 {session_id} 执行失败")
            return session_id

        output_text = session.get_last_assistant_message()
        from src.agent.session_checkpoint import checkpoint_enabled
        if checkpoint_enabled(session):
            # Execution completed. Recipient persistence failures cannot become
            # a second model-error result or consume the Cron attempt twice.
            result_handoff_started = True
            from src.cron.checkpoint_history import cron_snapshot, cron_turn_complete
            original_snapshot = await cron_snapshot(session)
            if not cron_turn_complete(session, original_snapshot):
                return session_id
            from src.agent.checkpoint_native_turns import snapshot_output
            output_text = snapshot_output(original_snapshot)
            from src.cron.checkpoint_history import prepare_cron_result, receive_cron_result, assert_no_later_run
            status = "silent" if not output_text.strip() or (job.silent_on_empty and _is_silent(output_text)) else "success"
            async with session._invoke_lock:
                await prepare_cron_result(session, job, status)
                assert_no_later_run(session_mgr, session)
                accepted = receive_cron_result(job_mgr, job, session, output_text)
                if accepted == "output_failed":
                    logger.warning("Cron 结果文件待重交 | job_id=%s | session_id=%s", job.id, session_id)
            return session_id

        await session.async_save(force=True, strict=True)

        # 空输出检测：无 assistant 消息或内容为空时标记为 silent
        if not output_text or not output_text.strip():
            mark_job_run(job, "silent", output_text)
            logger.info(f"Job {job.id} 静默完成 (empty output)")
        elif job.silent_on_empty and _is_silent(output_text):
            mark_job_run(job, "silent", output_text)
            logger.info(f"Job {job.id} 静默完成 (silent)")
        else:
            mark_job_run(job, "success", output_text)
            logger.info(f"Job {job.id} 执行成功")

    except Exception as e:
        if getattr(e, "code", None) == "cron_result_receipt_conflict":
            raise
        if result_handoff_started:
            logger.warning("Cron 结果接收持久化失败，保留原生结果待重交 | job_id=%s | session_id=%s", job.id, session_id)
            return session_id
        logger.exception(f"Job {job.id} 执行异常")
        try:
            mark_job_run(job, "error", "执行异常，请查看服务日志获取详情")
        except Exception as mark_err:
            logger.error(f"Job {job.id} mark_job_run 也失败: {mark_err}")
    return session_id
