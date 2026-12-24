"""
圆桌会议执行引擎与管理器

RoundtableRunner: 驱动一场圆桌会议的发言主循环
  - Phase 1: 固定轮询调度
  - Phase 2: 可插拔策略 + Moderator 决策 + 上下文压缩 + 共享记忆
  - Phase 3: 用户干预处理 + 暂停/恢复 + 结构化结论 + 并发安全

RoundtableManager: 管理所有 roundtable 的注册表、创建、启动、终止、持久化
"""
import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import SystemMessage, HumanMessage

from src.agent import turn_activity
from src.config import SESSIONS_DIR, ROUNDTABLE_MAX_IDLE_CYCLES
from src.core.llm_client import create_llm
from src.web.event_bus import event_bus
from src.roundtable.models import (
    Seat,
    TurnController,
    TranscriptEntry,
    RoundtableSession,
    ModeratorDecidesStrategy,
    Intervention,
)

logger = logging.getLogger("roundtable")


from .runner_loop import RoundtableRunner, _safe_truncate


# ============================================================
# RoundtableManager - 管理器
# ============================================================

class RoundtableManager:
    """
    管理所有圆桌会议的注册表。

    负责：
    - 创建、查询、删除 RoundtableSession
    - 启动/终止讨论的 asyncio.Task
    - 从磁盘加载历史会话
    """

    def __init__(self):
        self.sessions: dict[str, RoundtableSession] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._runner = RoundtableRunner()

    # ============ 创建 ============

    def create(
        self,
        topic: str,
        seats_config: list[dict],
        max_rounds: int = 3,
        strategy: str = "round_robin",
        compressor_config: dict | None = None,
    ) -> RoundtableSession:
        """
        创建一场新的圆桌会议。

        Args:
            topic: 讨论主题
            seats_config: 席位配置列表
            max_rounds: 最大轮次
            strategy: 调度策略 ("round_robin" | "moderator_decides")
            compressor_config: 上下文压缩配置
                {"enabled": bool, "window_size": int, "summary_interval": int}

        Returns:
            创建好的 RoundtableSession
        """
        seats = []
        for i, cfg in enumerate(seats_config):
            seat = Seat(
                seat_id=cfg.get("seat_id", f"seat-{i}"),
                role_name=cfg.get("role_name", f"角色{i+1}"),
                system_prompt=cfg.get("system_prompt", f"你是{cfg.get('role_name', f'角色{i+1}')}。"),
                temperature=cfg.get("temperature", 0.7),
                model_name=cfg.get("model_name"),
                allowed_tools=cfg.get("allowed_tools"),
                is_moderator=cfg.get("is_moderator", False),
            )
            seats.append(seat)

        # moderator_decides 策略要求至少有一个 moderator
        if strategy == "moderator_decides":
            has_moderator = any(s.is_moderator for s in seats)
            if not has_moderator:
                # 自动将第一个席位设为 moderator
                seats[0].is_moderator = True
                logger.warning(
                    f"moderator_decides 策略需要主持人，已自动将 {seats[0].role_name} 设为主持人"
                )

        session = RoundtableSession(
            topic=topic,
            seats=seats,
            max_rounds=max_rounds,
            strategy=strategy,
            compressor_config=compressor_config,
        )

        self.sessions[session.session_id] = session
        session.save()

        logger.info(
            f"Roundtable {session.session_id} 已创建: "
            f"topic={topic!r}, seats={len(seats)}, "
            f"strategy={strategy}, max_rounds={max_rounds}"
        )

        return session

    # ============ 启动 ============

    async def start(self, session_id: str) -> dict:
        """
        启动圆桌会议讨论。

        创建 asyncio.Task 驱动 RoundtableRunner。

        Returns:
            {"success": bool, "message": str}
        """
        session = self.sessions.get(session_id)
        if not session:
            return {"success": False, "message": f"未找到圆桌会议 {session_id}"}

        if session.status == "discussing":
            return {"success": False, "message": "该会议正在进行中"}

        if session.status == "ended":
            return {"success": False, "message": "该会议已结束"}

        try:
            turn_activity.ensure_accepting_user_turns()
        except turn_activity.RuntimeDraining as error:
            return {"success": False, "message": str(error)}

        # 创建异步任务
        task = asyncio.create_task(
            self._run_session(session),
            name=f"roundtable-{session_id}",
        )
        self._tasks[session_id] = task

        return {"success": True, "message": f"圆桌会议 {session_id} 已开始"}

    async def _run_session(self, session: RoundtableSession) -> None:
        """运行会议的包装器，处理异常和清理"""
        try:
            await self._runner.run(session)
        except asyncio.CancelledError:
            await self._finalize_interrupted_turn(session)
            session.status = "ended"
            session.ended_at = datetime.now(timezone.utc).isoformat()
            session.save()
        except Exception as e:
            logger.error(f"Roundtable {session.session_id} 运行异常: {e}", exc_info=True)
            await self._finalize_interrupted_turn(session)
            session.status = "ended"
            session.ended_at = datetime.now(timezone.utc).isoformat()
            session.save()
            await event_bus.emit_chat({
                "type": "rt_ended",
                "roundtable_id": session.session_id,
                "total_rounds": session.current_round,
                "transcript_count": len(session.transcript),
            })
        finally:
            self._tasks.pop(session.session_id, None)

    async def _finalize_interrupted_turn(self, session: RoundtableSession) -> None:
        """将用户已看到的部分发言固化，避免终止后历史回退。"""
        active_turn = dict(session.active_turn) if session.active_turn else None
        session.end_active_turn()
        if not active_turn:
            return

        seat_id = str(active_turn.get("seat_id") or "")
        speaker_name = str(active_turn.get("speaker_name") or seat_id)
        content = str(active_turn.get("content") or "")
        round_number = int(active_turn.get("round") or session.current_round)
        seat = session.get_seat(seat_id)
        if seat:
            seat.status = "idle"
        if not content:
            return

        entry = TranscriptEntry(
            speaker_seat_id=seat_id,
            speaker_name=speaker_name,
            content=content,
            round_number=round_number,
        )
        async with session._lock:
            session.transcript.append(entry)
        await event_bus.emit_chat({
            "type": "rt_turn_end",
            "roundtable_id": session.session_id,
            "seat_id": seat_id,
            "speaker_name": speaker_name,
            "round": round_number,
            "full_content": content,
            "interrupted": True,
        })

    # ============ 终止 ============

    async def stop(self, session_id: str) -> dict:
        """终止正在进行的圆桌会议"""
        session = self.sessions.get(session_id)
        if not session:
            return {"success": False, "message": f"未找到圆桌会议 {session_id}"}

        if session.status not in ("discussing", "paused"):
            return {"success": False, "message": f"会议当前状态为 {session.status}，无需终止"}

        # Phase 3: 如果暂停中，先恢复（让 runner 退出等待）
        if session.status == "paused":
            session.resume()

        task = self._tasks.get(session_id)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        session.status = "ended"
        session.ended_at = datetime.now(timezone.utc).isoformat()
        session.save()

        await event_bus.emit_chat({
            "type": "rt_ended",
            "roundtable_id": session_id,
            "total_rounds": session.current_round,
            "transcript_count": len(session.transcript),
        })

        logger.info(f"Roundtable {session_id} 已被手动终止")
        return {"success": True, "message": f"圆桌会议 {session_id} 已终止"}

    # ============ 暂停 / 恢复（Phase 3）============

    async def pause(self, session_id: str) -> dict:
        """暂停正在进行的圆桌会议"""
        session = self.sessions.get(session_id)
        if not session:
            return {"success": False, "message": f"未找到圆桌会议 {session_id}"}

        if session.pause():
            await event_bus.emit_chat({
                "type": "rt_paused",
                "roundtable_id": session_id,
                "round": session.current_round,
            })
            session.save()
            return {"success": True, "message": f"圆桌会议 {session_id} 已暂停"}
        return {"success": False, "message": f"会议当前状态为 {session.status}，无法暂停"}

    async def resume(self, session_id: str) -> dict:
        """恢复暂停的圆桌会议"""
        session = self.sessions.get(session_id)
        if not session:
            return {"success": False, "message": f"未找到圆桌会议 {session_id}"}

        if session.resume():
            await event_bus.emit_chat({
                "type": "rt_resumed",
                "roundtable_id": session_id,
                "round": session.current_round,
            })
            session.save()
            return {"success": True, "message": f"圆桌会议 {session_id} 已恢复"}
        return {"success": False, "message": f"会议当前状态为 {session.status}，无法恢复"}

    # ============ 用户干预（Phase 3）============

    async def inject(self, session_id: str, content: str) -> dict:
        """用户插话"""
        session = self.sessions.get(session_id)
        if not session:
            return {"success": False, "message": f"未找到圆桌会议 {session_id}"}

        if session.status not in ("discussing", "paused"):
            return {"success": False, "message": f"会议状态为 {session.status}，无法插话"}

        await session.intervention_queue.put(
            Intervention(intervention_type="inject", content=content)
        )
        return {"success": True, "message": "插话已提交"}

    async def nominate(self, session_id: str, target_seat_id: str | None = None,
                       target_name: str | None = None, content: str = "") -> dict:
        """点名某个 seat 发言"""
        session = self.sessions.get(session_id)
        if not session:
            return {"success": False, "message": f"未找到圆桌会议 {session_id}"}

        if session.status not in ("discussing", "paused"):
            return {"success": False, "message": f"会议状态为 {session.status}，无法点名"}

        # 验证目标 seat 存在
        target = None
        if target_seat_id:
            target = session.get_seat(target_seat_id)
        elif target_name:
            target = session.get_seat_by_name(target_name)

        if not target:
            return {"success": False, "message": f"未找到匹配的席位"}

        await session.intervention_queue.put(
            Intervention(
                intervention_type="nominate",
                content=content,
                target_seat_id=target.seat_id,
            )
        )
        return {"success": True, "message": f"已点名 {target.role_name}"}

    async def add_seat(self, session_id: str, seat_config: dict) -> dict:
        """动态添加席位"""
        session = self.sessions.get(session_id)
        if not session:
            return {"success": False, "message": f"未找到圆桌会议 {session_id}"}

        from src.config import ROUNDTABLE_MAX_SEATS
        if len(session.seats) >= ROUNDTABLE_MAX_SEATS:
            return {"success": False, "message": f"已达到最大席位数 {ROUNDTABLE_MAX_SEATS}"}

        if session.status in ("discussing", "paused"):
            # 运行中通过干预队列添加
            await session.intervention_queue.put(
                Intervention(
                    intervention_type="add_seat",
                    seat_config=seat_config,
                )
            )
            return {"success": True, "message": "席位添加请求已提交"}
        else:
            # 非运行状态直接添加
            new_seat = session.add_seat(seat_config)
            session.save()
            await event_bus.emit_chat({
                "type": "rt_seat_added",
                "roundtable_id": session_id,
                "seat": new_seat.to_dict(),
            })
            return {"success": True, "message": f"已添加席位 {new_seat.role_name}", "seat": new_seat.to_dict()}

    async def remove_seat(self, session_id: str, seat_id: str) -> dict:
        """动态移除席位"""
        session = self.sessions.get(session_id)
        if not session:
            return {"success": False, "message": f"未找到圆桌会议 {session_id}"}

        if len(session.seats) <= 2:
            return {"success": False, "message": "至少需要保留 2 个席位"}

        target = session.get_seat(seat_id)
        if not target:
            return {"success": False, "message": f"未找到席位 {seat_id}"}

        if target.status == "speaking":
            return {"success": False, "message": f"不能移除正在发言的席位 {target.role_name}"}

        if session.status in ("discussing", "paused"):
            # 运行中通过干预队列移除
            await session.intervention_queue.put(
                Intervention(
                    intervention_type="remove_seat",
                    target_seat_id=seat_id,
                )
            )
            return {"success": True, "message": "席位移除请求已提交"}
        else:
            # 非运行状态直接移除
            removed = session.remove_seat(seat_id)
            if removed:
                session.save()
                await event_bus.emit_chat({
                    "type": "rt_seat_removed",
                    "roundtable_id": session_id,
                    "seat_id": seat_id,
                    "role_name": removed.role_name,
                })
                return {"success": True, "message": f"已移除席位 {removed.role_name}"}
            return {"success": False, "message": "移除失败"}

    # ============ 删除 ============

    async def delete(self, session_id: str) -> dict:
        """删除圆桌会议"""
        session = self.sessions.get(session_id)
        if not session:
            return {"success": False, "message": f"未找到圆桌会议 {session_id}"}

        if session.status == "discussing":
            return {"success": False, "message": "不能删除正在进行的会议，请先终止"}

        # 清理任务
        task = self._tasks.get(session_id)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._tasks.pop(session_id, None)

        # 从内存中移除
        del self.sessions[session_id]
        event_bus.clear_roundtable(session_id)

        # 删除持久化文件
        file_path = SESSIONS_DIR / f"{session_id}.json"
        if file_path.exists():
            file_path.unlink()

        logger.info(f"Roundtable {session_id} 已删除")
        return {"success": True, "message": f"圆桌会议 {session_id} 已删除"}

    # ============ 查询 ============

    def get(self, session_id: str) -> RoundtableSession | None:
        """获取指定的圆桌会议"""
        return self.sessions.get(session_id)

    def list_all(self) -> list[dict]:
        """列出所有圆桌会议的摘要"""
        return [s.get_summary() for s in self.sessions.values()]

    # ============ 持久化加载 ============

    def load_sessions(self) -> None:
        """从磁盘加载所有已保存的 roundtable 会话"""
        if not SESSIONS_DIR.exists():
            return

        for file_path in SESSIONS_DIR.glob("rt-*.json"):
            try:
                session = RoundtableSession.load(file_path.stem)
                if session:
                    # 恢复时，之前 discussing 的视为异常中断
                    if session.status == "discussing":
                        session.status = "ended"
                        session.ended_at = datetime.now(timezone.utc).isoformat()
                        session.save()
                    self.sessions[session.session_id] = session
                    logger.info(f"已加载 Roundtable: {session.session_id}")
            except Exception as e:
                logger.error(f"加载 roundtable {file_path.stem} 失败: {e}")

    # ============ 关闭 ============

    async def shutdown(self) -> None:
        """关闭所有运行中的会议并保存状态"""
        for session_id, task in list(self._tasks.items()):
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        for session in self.sessions.values():
            if session.status == "discussing":
                session.status = "ended"
                session.ended_at = datetime.now(timezone.utc).isoformat()
            session.save()

        self._tasks.clear()
        logger.info("RoundtableManager 已关闭，所有会议状态已保存")
