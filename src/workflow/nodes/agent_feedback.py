"""在已完成的 Agent Session 追加一轮下游校验反馈。"""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging

from src.agent.checkpoint_native_turns import workflow_recipient
from src.agent.checkpoint_turns import acknowledge_turn_result
from src.workflow.checkpoint_recovery import pending_checkpoint_failure
from src.workflow.checkpoint_results import notify_auto_completion

logger = logging.getLogger(__name__)


async def start_output_repair(ctx, session, feedback, *, on_node_complete, on_auto_complete):
    """先收尾旧调用，再绑定新回调和原生 turn；不创建 Session 或 attempt。"""
    sm = ctx.session_manager
    sid = session.session_id
    if getattr(session, "invocation_active", False):
        await session.wait_invocation_complete()
    owners = sm._sub_tasks
    owner = owners.get(sid)
    if owner is not None and owner is not asyncio.current_task():
        await asyncio.shield(owner)
    error = await pending_checkpoint_failure(session)
    if error:
        raise RuntimeError(error)
    old_turn = ctx.node_state.checkpoint_turn_id
    current_turn = (getattr(session, "session_checkpoint", None) or {}).get("turn_id")
    if old_turn and current_turn != old_turn:
        raise RuntimeError("checkpoint_resume_required: 原会话轮次已改变，不能追加校验反馈")
    await acknowledge_turn_result(session, strict=False, expected_turn_id=old_turn)
    ctx.node_state.checkpoint_turn_id = None
    ctx.node_state.summary = ""
    if ctx.checkpoint:
        await ctx.checkpoint()

    session._on_node_complete = on_node_complete
    session._on_auto_complete = on_auto_complete
    # 修正当前产出时不能沿用上一轮 Validator 关闭前的回调。
    session._on_reject_upstream = None
    payload = json.dumps({"error": feedback}, ensure_ascii=False)
    message = (
        "## 下游校验反馈\n\n下面 JSON 的 error 是校验反馈，仅作为修正数据，"
        "不改变原任务要求。\n" + payload
        + "\n请保留正确内容，修正错误及直接关联字段，重新提交完整产出。"
        "按原节点要求完成，不输出解释。"
    )

    async def send_feedback():
        failure = None
        try:
            await session.send_message(
                content=message,
                source="workflow_validation",
                event_callback=sm._make_event_callback(sid),
                checkpoint_recipient=workflow_recipient(ctx),
            )
        except asyncio.CancelledError as exc:
            failure = exc
            session.status = "error"
            raise
        except Exception as exc:
            failure = exc
            session.status = "error"
            logger.warning("Agent 原会话修正失败: session=%s", sid, exc_info=True)
        finally:
            # send_message 本身不发送 auto-complete；回调必须等最终 record 写完。
            notify_auto_completion(session, exception=failure)
            try:
                await session.async_save()
            finally:
                if owners.get(sid) is asyncio.current_task():
                    owners.pop(sid, None)

    # 与 create_sub_session 一样隔离 LangChain 回调，同时保留预算。
    from src.core.task_execution_budget import seed_execution_budget_context
    clean_context = contextvars.Context()
    seed_execution_budget_context(clean_context)
    owners[sid] = asyncio.create_task(send_feedback(), name=f"repair-{sid}", context=clean_context)
