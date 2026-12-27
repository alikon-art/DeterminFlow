"""

Agent 会话抽象 - 自包含的对话单元



每个 AgentSession 内置 LangChain 消息累积、预编译 Graph、工具列表，

通过 inbox 消息队列 + 消费循环驱动对话。

主/子会话的底层完全一致，差异由上层控制（工具权限、通信工具等）。

"""

import uuid

import json

import time

import asyncio

import logging

from contextlib import asynccontextmanager

from copy import deepcopy

from dataclasses import dataclass, field

from datetime import datetime, timezone

from decimal import Decimal, InvalidOperation

from typing import Callable, Awaitable, Any, TYPE_CHECKING



from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from openai import BadRequestError, ContentFilterFinishReasonError



import src.config as config

from src.config import SESSIONS_DIR, LANGGRAPH_RECURSION_LIMIT, USER_INJECTION_CONFIG_FILE
from src.core.message_attachments import retain_message_attachments
from src.agent.session_history import SessionHistoryMixin, stored_message_high_water
from src.agent.session_catalog import display_title
from src.core.portable_model_history import assistant_replay_metadata

from src.core.utils import (
    trim_langchain_messages,
    _sanitize_tool_pairs,
    is_visible_to_frontend,
    message_content_reasoning,
    message_content_text,
)
from src.core.tool_resolution import pending_tool_resolution_metadata
from src.core.model_call_metering import (
    bind_model_usage_observer,
    reset_model_usage_observer,
)
from src.core.task_execution_budget import note_stream_usage, stream_usage_metadata
from src.core.tool_errors import stopped_call_content
from pydantic import ValidationError
from src.agent.record_projection import merge_record_tail, model_record_entry, record_matches_prefix
from src.core.turn_inputs import (
    is_steer_entry, is_steer_message, is_turn_start_entry, is_turn_start_message,
    restore_user_message, steer_message_fields,
)
from src.agent.message_context import (
    compose_user_model_content,
)
from src.agent.session_errors import (
    is_content_exists_risk_error,
    keeps_running_after_recoverable_interrupt,
    workflow_interrupt_public_message,
)
from src.agent.tool_resume import blocks_new_user_message
from src.compression.checker import get_compression_checker
from src.compression.scheduler import get_compression_scheduler
from src.agent.session_checkpoint import (
    SessionCheckpointMixin, checkpoint_enabled, parse_checkpoint_kind, parse_checkpoint_reference,
    CheckpointResumeRequired, checkpoint_graph_recursion_limit,
)
from src.agent import turn_activity
from src.agent.session_stop import SessionStopMixin, settle_checkpoint_cleanup
from src.agent.session_follow_ups import STEER_DELIVERY, STEER_SETTLEMENT, SessionFollowUpsMixin
from src.agent.session_merge import SessionMergeMixin
from src.agent.input_receipt import InputReceiptMixin, InputNotReceivedError, unaccepted_input

# ============================================================
# 独立文件 I/O 线程池 — 与默认线程池隔离，避免与 LangGraph ToolNode 竞争
# ============================================================
from concurrent.futures import ThreadPoolExecutor

# I/O 线程池大小：从 settings.json 读取，默认 32
# 百级并发 Agent 时每个 session 频繁 async_save → _flush_to_disk，
# 需要足够线程避免 run_in_executor 阻塞事件循环
import os as _os
_IO_POOL_SIZE = int(_os.getenv("IO_THREAD_POOL_SIZE", "32"))
_io_executor = ThreadPoolExecutor(max_workers=_IO_POOL_SIZE, thread_name_prefix="session-io")

# 并发刷盘上限：限制 flush_all 同时进行的 _flush_to_disk 数量
# 防止 100+ session 同时刷盘时 ThreadPoolExecutor 被瞬间塞满
_IO_FLUSH_SEMAPHORE = int(_os.getenv("IO_FLUSH_SEMAPHORE", "16"))

# 刷盘间隔（秒）— 内存缓存模式下的定时刷盘周期
_PERSIST_INTERVAL = 5.0



if TYPE_CHECKING:

    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.tools import BaseTool
    from src.session_runtime.host import SessionHost



logger = logging.getLogger(__name__)


# ============================================================
# 用户消息注入功能
# ============================================================

_injection_config_cache: tuple[float, dict[str, Any]] = (0.0, {"sections": []})


def _load_user_injection_config() -> dict[str, Any]:
    """加载用户消息注入配置（带 mtime 缓存，仅文件变化时重新读取）"""
    global _injection_config_cache
    try:
        if USER_INJECTION_CONFIG_FILE.exists():
            mtime = USER_INJECTION_CONFIG_FILE.stat().st_mtime
            if mtime == _injection_config_cache[0]:
                return _injection_config_cache[1]
            with open(USER_INJECTION_CONFIG_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
            _injection_config_cache = (mtime, data)
            return data
    except Exception as e:
        logger.warning(f"加载用户消息注入配置失败: {e}")
    return {"sections": []}


def _replace_placeholders(content: str, metadata: dict[str, Any]) -> str:
    """替换内容中的占位符"""
    from datetime import datetime, timezone, timedelta
    
    # 北京时间 UTC+8
    beijing_tz = timezone(timedelta(hours=8))
    now = datetime.now(beijing_tz)
    
    # 默认占位符映射
    placeholders: dict[str, str] = {
        "{{timestamp}}": now.isoformat(),
        "{{timezone}}": "Asia/Shanghai (UTC+8)",
        "{{date}}": now.strftime("%Y-%m-%d"),
        "{{time}}": now.strftime("%H:%M:%S"),
        "{{year}}": str(now.year),
        "{{month}}": str(now.month),
        "{{day}}": str(now.day),
        "{{hour}}": str(now.hour),
        "{{minute}}": str(now.minute),
        "{{second}}": str(now.second),
    }
    
    # 添加元数据中的占位符
    for key, value in metadata.items():
        placeholders[f"{{{{{key}}}}}"] = str(value)
    
    # 替换占位符
    for placeholder, value in placeholders.items():
        content = content.replace(placeholder, value)
    
    return content


def _build_injection_content(metadata: dict[str, Any] | None = None) -> tuple[str, list[dict[str, Any]]]:
    """
    构建用户消息注入内容
    
    Returns:
        tuple: (注入内容字符串, 注入元信息列表)
    """
    if not config.USER_MESSAGE_INJECTION_ENABLED:
        return "", []

    injection_config = _load_user_injection_config()
    sections = injection_config.get("sections", [])
    
    # 按order排序，只处理启用的sections
    enabled_sections = sorted(
        [s for s in sections if s.get("enabled", True)],
        key=lambda x: x.get("order", 0)
    )
    
    injection_parts: list[str] = []
    injection_meta: list[dict[str, Any]] = []
    
    for section in enabled_sections:
        content = section.get("content", "")
        if content:
            # 替换占位符
            replaced_content = _replace_placeholders(content, metadata or {})
            injection_parts.append(replaced_content)
            
            # 记录注入元信息
            injection_meta.append({
                "name": section.get("name", "unknown"),
                "content": replaced_content,
                "token_estimate": section.get("token_estimate", 0),
            })
    
    return "\n".join(injection_parts), injection_meta


from src.agent.checkpoint_branches import SessionBranchMixin
from src.agent.session_invoke import SessionInvokeMixin
from src.agent.session_invoke_stream import SessionInvokeStreamMixin
from src.agent.session_inbox import SessionInboxMixin
from src.agent.session_message import SessionMessage, _InboxDeferred
from src.agent.session_record import SessionRecordMixin
from src.agent.session_recovery import SessionRecoveryMixin, _NATIVE_FALLBACK_MAX_CHARS
from src.agent.session_setup import SessionSetupMixin
from src.agent.session_state import SessionStateMixin
from src.agent.session_tool_match import (
    _build_tool_call_slots,
    _canonical_tool_args,
    _resolve_pending_tool_run_id,
    _resolve_tool_start_slot,
)
from src.agent.session_turn import SessionTurnMixin
from src.agent.session_usage import SessionUsageMixin, _serialize_tool_calls, _usage_field, _usage_int


class AgentSession(
    SessionBranchMixin, SessionCheckpointMixin, SessionStopMixin, InputReceiptMixin,
    SessionHistoryMixin, SessionFollowUpsMixin, SessionMergeMixin,
    SessionSetupMixin,
    SessionInboxMixin,
    SessionTurnMixin,
    SessionInvokeMixin,
    SessionInvokeStreamMixin,
    SessionRecoveryMixin,
    SessionUsageMixin,
    SessionRecordMixin,
    SessionStateMixin,
):

    """自包含的 Agent 会话单元。



    既管理对话数据（消息历史、序列化），也承载对话驱动能力

    （Graph 编译、消息发送、流式事件输出）。

    主/子会话使用相同的底层，区别仅在上层注入的工具集和配置。



    对话驱动模型：

    - 外部通过 enqueue() 向 inbox 投递消息

    - 内部 _consume_loop() 持续消费 inbox，逐条调用 _invoke_graph()

    - 正在处理的消息不会被打断，新消息排队等待

    - 人类消息优先于 Agent 间消息

    """

    # ============================================================

    # 持久化

    # ============================================================



    def save(self):
        """Durably save authoritative JSON, retaining pending index work on SQL failure."""
        from src.session_index.sync import persist_source
        file_path = SESSIONS_DIR / f"{self.session_id}.json"
        try:
            persist_source("session", file_path, self.to_dict, data_dir=SESSIONS_DIR.parent,
                           sanitize=self._sanitize_dict,
                           on_saved=lambda revision: setattr(self, "storage_revision", revision))
        except (IOError, OSError) as e:
            self._logger.error(f"保存会话失败: {e}")
            raise

    @staticmethod
    def _sanitize_dict(data: dict) -> dict:
        """降级序列化：将不可 JSON 序列化的值转为 str。"""
        import copy
        result = copy.deepcopy(data)
        def _walk(obj):
            if isinstance(obj, dict):
                for k, v in list(obj.items()):
                    if isinstance(v, (dict, list)):
                        _walk(v)
                    else:
                        try:
                            json.dumps(v, ensure_ascii=False)
                        except (TypeError, ValueError):
                            obj[k] = str(v)
            elif isinstance(obj, list):
                for i, v in enumerate(obj):
                    if isinstance(v, (dict, list)):
                        _walk(v)
                    else:
                        try:
                            json.dumps(v, ensure_ascii=False)
                        except (TypeError, ValueError):
                            obj[i] = str(v)
        _walk(result)
        return result

    async def async_save(self, force: bool = False, strict: bool = False):
        """标记会话为脏（需持久化），由全局定时刷盘统一处理。

        默认情况下不立即写盘，仅标记 _save_dirty。全局定时器每 5 秒
        扫描所有活跃 session，将脏 session 批量刷盘。这样 100 个并发
        agent 每秒产生的数千次 async_save 调用，实际只产生 ~20 次文件写入。

        Args:
            force: 强制立即刷盘（用于 session 销毁、关键状态变更等场景）
            strict: 写盘失败时向调用方抛出异常。默认保持现有宽容行为，
                仅供销毁前的最终保存等必须 fail-closed 的生命周期边界使用。
        """
        self._save_dirty = True
        if force:
            self._logger.debug("[IO] force save: session=%s", self.session_id)
            await self._flush_to_disk(strict=strict)

    async def _flush_to_disk(self, strict: bool = False):
        """将当前内存状态写入磁盘（使用独立线程池，非默认池）。"""
        async with self._save_lock:
            if not self._save_dirty:
                return
            self._save_dirty = False
            try:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(_io_executor, self.save)
            except asyncio.CancelledError:
                # executor 中的 save 可能仍在收尾；在无法确认落盘完成时保守保留脏位。
                self._save_dirty = True
                raise
            except Exception as e:
                # 写盘失败时必须继续保留脏位，供全局定时器或生命周期调用方重试。
                # strict 模式额外把异常传到调用边界，阻止尚未落盘的 session 被注销。
                self._save_dirty = True
                self._logger.error(f"异步保存会话失败: {e}")
                if strict:
                    raise



    @classmethod

    def load(cls, session_id: str) -> "AgentSession | None":

        file_path = SESSIONS_DIR / f"{session_id}.json"

        if not file_path.exists():

            return None

        try:

            with open(file_path, "r", encoding="utf-8") as f:

                data = json.load(f)

            return cls.from_dict(data)

        except (json.JSONDecodeError, IOError) as e:

            logger.error(f"加载会话 {session_id} 失败: {e}")

            return None


# ============================================================
# 全局定时刷盘管理器
# ============================================================

class SessionPersistenceManager:
    """全局定时刷盘：每 _PERSIST_INTERVAL 秒扫描所有活跃 session，
    将标记为脏的 session 批量写入磁盘。

    设计目标：
    - 100+ 并发 agent 时，每秒数千次 async_save() 调用仅标记脏位，
      实际文件写入降至 ~20 次/5秒（所有 session 合计）
    - 使用独立 _io_executor 线程池，不与 LangGraph ToolNode 竞争
    """

    def __init__(self):
        self._sessions: dict[str, AgentSession] = {}
        self._timer_task: asyncio.Task | None = None
        self._flush_semaphore = asyncio.Semaphore(_IO_FLUSH_SEMAPHORE)

    def register(self, session: AgentSession):
        """注册 session 到刷盘管理器。"""
        self._sessions[session.session_id] = session

    def unregister(self, session_id: str):
        """注销 session（销毁前应先强制刷盘）。"""
        self._sessions.pop(session_id, None)

    def start(self):
        """启动定时刷盘循环。"""
        if self._timer_task and not self._timer_task.done():
            return
        self._timer_task = asyncio.create_task(self._flush_loop(), name="session-persistence")

    async def stop(self):
        """停止定时刷盘循环，强制刷盘所有脏 session。"""
        if self._timer_task:
            self._timer_task.cancel()
            try:
                await asyncio.wait_for(self._timer_task, timeout=5.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
            self._timer_task = None
        # 停止前强制刷盘所有脏 session
        await self.flush_all()

    async def _replay_pending_index(self):
        # Reuse the existing service lifecycle for a bounded pending batch,
        # including when the earlier source save succeeded and is no longer dirty.
        from src.session_index.sync import replay_pending
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(_io_executor, lambda: replay_pending(SESSIONS_DIR.parent, limit=32))
        except Exception as exc:
            logger.warning("Session index pending scan deferred: error=%s", type(exc).__name__)

    async def flush_all(self):
        """立即刷盘所有脏 session（Semaphore 限流，防止 ThreadPoolExecutor 饱和）。"""
        dirty_sessions = [s for s in list(self._sessions.values()) if s._save_dirty]
        if not dirty_sessions:
            await self._replay_pending_index()
            return
        logger.debug(
            "[IO] flush_all 开始: dirty_sessions=%d, active_sessions=%d",
            len(dirty_sessions), len(self._sessions),
        )
        _ts = time.time()
        # 使用 Semaphore 限制并发刷盘数，防止 N 个 session 同时 run_in_executor
        # 耗尽 _io_executor 线程池，导致事件循环阻塞
        async def _flush_one(session):
            async with self._flush_semaphore:
                await session._flush_to_disk()
        await asyncio.gather(
            *(_flush_one(s) for s in dirty_sessions),
            return_exceptions=True,
        )
        _elapsed = time.time() - _ts
        if _elapsed > 1.0:
            logger.warning(
                "[IO] flush_all 慢刷盘: dirty_sessions=%d, 耗时=%.2fs",
                len(dirty_sessions), _elapsed,
            )
        else:
            logger.debug(
                "[IO] flush_all 完成: dirty_sessions=%d, 耗时=%.2fs",
                len(dirty_sessions), _elapsed,
            )
        # Source persistence takes precedence over an index outage/backlog.
        await self._replay_pending_index()

    async def _flush_loop(self):
        """定时刷盘循环。"""
        try:
            while True:
                await asyncio.sleep(_PERSIST_INTERVAL)
                await self.flush_all()
                # A failed saver read leaves a paused queue. Probe one idle
                # session per tick so recovery also works without a client.
                for session in list(self._sessions.values()):
                    if (session.merged_taken and not session.invocation_active
                            and not session._invoke_lock.locked()):
                        session.schedule_merge_reconciliation()
                        break
                for session in list(self._sessions.values()):
                    if (session.follow_ups_taken and session._follow_up_reconciling
                            and session._follow_up_reconcile_task is None
                            and not session._invoke_lock.locked() and checkpoint_enabled(session)):
                        session.schedule_follow_up_reconciliation()
                        break
        except asyncio.CancelledError:
            pass


# 全局单例
_persistence_manager = SessionPersistenceManager()
