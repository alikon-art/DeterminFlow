"""Run automatic archive and deletion inside the Controller.

Only the Controller starts this service; a Workflow executor never does. Each
pass applies the saved settings to Workflow Tasks and to chat conversations,
each with its own switches: units last active longer ago than the delete
window are deleted, archived or not, and units past the archive window are
packed. Nothing runs while every switch is off or the runtime is draining.
A pinned conversation is never touched by a pass; while the pins cannot be
read, a pass leaves every conversation alone. A pass that is under way ends
between two units once the runtime drains or the service stops; the next pass
takes up the rest. ``archive_now`` archives one
conversation on request with the same checks, whatever the switches say.
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.agent.session_access import access_session, session_action_activate_main_session
from src.agent.session_pins import PinsUnreadable, session_pin_store
from src.agent.turn_activity import RuntimeDraining, ensure_accepting_user_turns
from src.core.principal import OPERATOR, Principal
from src.session_index.journal import atomic_write_json
from src.storage_retention.archive import (
    UnitChanged, archive_unit, delete_archived_unit, list_archives, restore_unit,
)
from src.storage_retention.settings import GROUPS, StorageSettings, StorageSettingsStore
from src.storage_retention.units import (
    StorageUnit, TaskHeaders, cron_session_ids, discover_chat_units, discover_workflow_units, parse_timestamp,
)

logger = logging.getLogger(__name__)

FIRST_RUN_DELAY_SECONDS = 300
RUN_INTERVAL_SECONDS = 3600
UNITS_PER_ACTION = 2000
# Archiving now ignores how long a conversation has been idle.
NO_CUTOFF = datetime(9999, 12, 31, tzinfo=timezone.utc)
# A window that just switched away from the conversation may still be closing.
VIEWER_WAIT_SECONDS = 1.0
VIEWER_POLL_SECONDS = 0.05

REFUSAL_MESSAGES = {
    "not_chat_root": "只有对话会话可以归档",
    "busy": "存储整理进行中，请稍后再试",
    "draining": "服务正在维护，请稍后再试",
    "session_busy": "会话正在运行",
    "terminal_running": "会话的终端还在运行",
    "session_viewed": "会话在其他窗口打开着",
    "task_reference": "会话关联了工作流任务，暂不能归档",
    "task_active": "会话关联了工作流任务，暂不能归档",
    "foreign_task": "会话关联了工作流任务，暂不能归档",
    "cron_reference": "有定时任务引用这个会话",
    "checkpoint_lineage": "它是分叉出来的会话，或被分叉过，暂不能归档",
    "timestamp_unknown": "会话的时间记录不完整，暂不能归档",
    "task_ref_invalid": "会话关联的任务标识无效，暂不能归档",
    "members_changed": "会话刚刚有变化，请稍后再试",
    "session_unreadable": "会话文件无法读取，暂不能归档",
    "empty": "会话没有可归档的内容",
}


class ArchiveRefused(RuntimeError):
    """The conversation stays in place; ``code`` says why."""

    def __init__(self, code: str):
        super().__init__(REFUSAL_MESSAGES.get(code, f"暂不能归档（{code}）"))
        self.code = code


class _PassInterrupted(Exception):
    """The runtime drains or the service stops; the units left wait for a later pass."""


class StorageRetentionService:
    def __init__(self, *, settings_store: StorageSettingsStore, session_manager: Any,
                 data_dir: Path, archive_dir: Path | None = None):
        self._settings_store = settings_store
        self._session_mgr = session_manager
        self._data_dir = Path(data_dir)
        self._archive_dir = Path(archive_dir) if archive_dir is not None else self._data_dir / "archive"
        self._lock = asyncio.Lock()
        self._task: asyncio.Task | None = None
        self._stop_event = asyncio.Event()
        self._archives: list[dict[str, Any]] | None = None
        self._task_headers = TaskHeaders()
        self._pins = session_pin_store(self._data_dir)

    @property
    def settings_store(self) -> StorageSettingsStore:
        return self._settings_store

    def settings(self) -> StorageSettings:
        return self._settings_store.load()

    async def replace_settings(self, settings: StorageSettings) -> None:
        await asyncio.to_thread(self._settings_store.save, settings)

    async def start(self) -> None:
        if self._task and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="storage-retention")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    async def _run_loop(self) -> None:
        delay = FIRST_RUN_DELAY_SECONDS
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                break
            except asyncio.TimeoutError:
                pass
            delay = RUN_INTERVAL_SECONDS
            try:
                await self.run_once(trigger="schedule")
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("存储自动管理执行异常")

    async def run_once(self, *, trigger: str) -> dict[str, Any]:
        """Apply the saved settings once; returns what was archived and deleted."""
        async with self._lock:
            # Calibration samples have a fixed 30-day retention that does not
            # depend on the archive and delete switches below.
            await self._prune_token_calibration_samples()
            settings = self.settings()
            now = datetime.now(timezone.utc)
            result: dict[str, Any] = {"trigger": trigger, "started_at": now.isoformat(), "status": "ok",
                                      "archived": 0, "deleted": 0, "errors": 0, "skipped": {}}
            if not settings.enabled:
                result["status"] = "disabled"
                return result
            try:
                ensure_accepting_user_turns()
            except RuntimeDraining:
                result["status"] = "draining"
                return result
            skipped: Counter = Counter()
            not_due: dict[str, Counter] = {}
            try:
                chat = settings.chat_auto_archive or settings.chat_auto_delete
                pinned = await self._read_pins() if chat else frozenset()
                entries, cron_ids, headers = await asyncio.to_thread(self._snapshot, chat)
                removed: set[str] = set()
                for group in GROUPS:
                    if group == "chat" and pinned is None:
                        # Without the pins no conversation is known to be safe to touch.
                        skipped["pins_unreadable"] += 1
                        continue
                    archive, archive_days, delete, delete_days = settings.group(group)
                    # Deleting first keeps a unit past both windows from being packed and then removed.
                    for enabled, days, pack in ((delete, delete_days, False), (archive, archive_days, True)):
                        if not enabled:
                            continue
                        cutoff = now - timedelta(days=days)
                        if not pack:
                            await self._delete_expired_archives(group, cutoff, result)
                        units, not_due[group] = await self._discover(
                            group, entries, cron_ids, headers, cutoff, removed, pinned=pinned or frozenset())
                        for unit in units[:UNITS_PER_ACTION]:
                            self._ensure_pass_may_continue()
                            if await self._remove_live_unit(unit, cutoff, now, pack=pack, result=result,
                                                            skipped=skipped, removed=removed):
                                result["archived" if pack else "deleted"] += 1
            except _PassInterrupted:
                result["status"] = "interrupted"
            except Exception as exc:
                logger.exception("存储自动管理未能完成本轮")
                result["status"] = "failed"
                result["error"] = type(exc).__name__
            result["skipped"] = dict(sorted(sum(not_due.values(), skipped).items()))
            result["finished_at"] = datetime.now(timezone.utc).isoformat()
            self._archives = None
            await asyncio.to_thread(self._write_last_run, result)
            logger.info("存储自动管理: trigger=%s status=%s archived=%s deleted=%s errors=%s skipped=%s",
                        trigger, result["status"], result["archived"], result["deleted"],
                        result["errors"], result["skipped"])
            return result

    def _ensure_pass_may_continue(self) -> None:
        # Unloading a conversation can swallow the cancellation stop() sends, so the event is checked too.
        if self._stop_event.is_set():
            raise _PassInterrupted
        try:
            ensure_accepting_user_turns()
        except RuntimeDraining as exc:
            raise _PassInterrupted from exc

    async def _read_pins(self) -> frozenset[str] | None:
        """The pinned conversations; None when the pins file cannot be read."""
        try:
            return frozenset(await asyncio.to_thread(self._pins.pins))
        except PinsUnreadable:
            logger.warning("置顶记录无法读取，本轮存储自动管理跳过对话")
            return None

    async def archive_now(self, session_id: str, *, principal: Principal = OPERATOR) -> dict[str, Any]:
        """Archive the conversation ``session_id`` roots now, whatever the switches and its age.

        It goes through the same checks as an automatic pass. Raises
        ``LookupError`` for an unknown session and ``ArchiveRefused`` when the
        conversation stays.
        """
        from src.storage_retention.units import is_chat_root

        try:
            ensure_accepting_user_turns()
        except RuntimeDraining as exc:
            raise ArchiveRefused("draining") from exc
        if self._lock.locked():
            # An automatic pass may be moving this very conversation; it is not queued behind it.
            raise ArchiveRefused("busy")
        manager = self._session_mgr
        session = access_session(manager, session_id, principal=principal, check_entry=False)
        if session is None:
            raise LookupError(session_id)
        if not is_chat_root(session):
            raise ArchiveRefused("not_chat_root")
        async with self._lock:
            # Work that is running refuses at once; what is only unsaved is saved first,
            # so the files discovery reads are the whole conversation.
            if (blocker := await manager.save_idle_tree(session_id)) is not None:
                raise ArchiveRefused(blocker)
            entries, cron_ids, headers = await asyncio.to_thread(self._snapshot, True)
            units, skipped = await self._discover(
                "chat", entries, cron_ids, headers, NO_CUTOFF, set(), target_root_id=session_id)
            if not units:
                raise ArchiveRefused(next(iter(skipped), "not_chat_root"))
            unit = units[0]
            blocker = manager.storage_blocker(unit.session_ids)
            if blocker == "session_viewed" and manager.storage_blocker(unit.session_ids, viewers=False) is None:
                loop = asyncio.get_running_loop()
                deadline = loop.time() + VIEWER_WAIT_SECONDS
                while blocker == "session_viewed" and loop.time() < deadline:
                    await asyncio.sleep(VIEWER_POLL_SECONDS)
                    blocker = manager.storage_blocker(unit.session_ids)
            if blocker is not None:
                raise ArchiveRefused(blocker)
            now = datetime.now(timezone.utc)
            result: dict[str, Any] = {"errors": 0}
            refused: Counter = Counter()
            manifest = await self._remove_live_unit(unit, None, now, pack=True, result=result,
                                                    skipped=refused, removed=set())
            if manifest is None:
                if refused:
                    raise ArchiveRefused(next(iter(refused)))
                raise RuntimeError(f"conversation archive failed: {unit.unit_id}")
            self._archives = None
            settings = self.settings()
            last_active = parse_timestamp(manifest.get("last_active_at"))
            delete_at = (last_active + timedelta(days=settings.chat_delete_days)
                         if settings.chat_auto_delete and last_active is not None else None)
            logger.info("对话已立即归档: %s", unit.unit_id)
            return {"archived": True, "unit_id": unit.unit_id, "session_ids": list(manifest["session_ids"]),
                    "delete_at": delete_at.isoformat() if delete_at is not None else None}

    async def _prune_token_calibration_samples(self) -> None:
        try:
            from src.token_calibration.service import prune_samples_now

            removed = await asyncio.to_thread(prune_samples_now)
            if removed:
                logger.info("Token 校准样本过期清理: removed=%s", removed)
        except Exception as exc:
            logger.warning("Token 校准样本过期清理失败 (error=%s)", type(exc).__name__)

    def _snapshot(self, chat: bool):
        """A private catalog of the sessions on disk; the live one is left alone."""
        from src.agent.session_catalog import SessionCatalog
        from src.agent.session_catalog_hydration import hydrate_session_catalog

        catalog = SessionCatalog()
        hydrate_session_catalog(catalog, sessions_dir=self._data_dir / "sessions", allow_backfill=False)
        headers = self._task_headers.scan(self._data_dir / "workflows") if chat else []
        return catalog.values(), cron_session_ids(self._data_dir / "cron" / "jobs.json"), headers

    async def _discover(self, group: str, entries, cron_ids, headers, cutoff, removed: set[str], *,
                        pinned: frozenset[str] = frozenset(),
                        target_root_id: str | None = None) -> tuple[list[StorageUnit], Counter]:
        remaining = [metadata for metadata in entries if metadata.session_id not in removed]
        if group == "chat":
            units, skipped = await asyncio.to_thread(
                discover_chat_units, remaining, task_headers=headers, cutoff=cutoff, cron_ids=cron_ids,
                pinned=pinned, target_root_id=target_root_id)
            task_sessions = {entry.session_id for entry in remaining if entry.task_id}
            task_sessions.update(sid for header in headers for sid in header.session_ids)
            eligible = [
                unit for unit in units
                if not unit.attached_tasks and task_sessions.isdisjoint(unit.session_ids)
            ]
            if len(eligible) != len(units):
                skipped["task_reference"] += len(units) - len(eligible)
            return eligible, skipped
        return await asyncio.to_thread(
            discover_workflow_units, remaining, workflows_dir=self._data_dir / "workflows",
            sessions_dir=self._data_dir / "sessions", cutoff=cutoff, cron_ids=cron_ids)

    async def _remove_live_unit(self, unit: StorageUnit, cutoff: datetime | None, now: datetime, *, pack: bool,
                                result: dict[str, Any], skipped: Counter,
                                removed: set[str]) -> dict[str, Any] | None:
        """Move one unit away; returns its manifest, or None when it stays."""
        manager = self._session_mgr
        chat = unit.kind == "chat"
        blocker = manager.storage_blocker(unit.session_ids)
        if not chat and blocker is None and any(
            access_session(manager, sid, principal=OPERATOR, check_entry=False, hot_only=True) is not None
            for sid in unit.session_ids
        ):
            blocker = "session_loaded"
        if blocker is not None:
            skipped[blocker] += 1
            return None
        manager.hold_for_storage(unit.session_ids)
        manifest = None
        try:
            if chat and not await manager.unload_idle_sessions(unit.session_ids):
                raise UnitChanged("session_busy")
            manifest = await asyncio.to_thread(
                archive_unit, unit, data_dir=self._data_dir, archive_dir=self._archive_dir,
                cutoff=cutoff, now=now, pack=pack)
        except UnitChanged as exc:
            skipped[exc.reason] += 1
        except Exception:
            logger.exception("存储单元处理失败: %s", unit.unit_id)
            result["errors"] += 1
        finally:
            manager.release_storage_hold(unit.session_ids)
        if manifest is None:
            if chat:
                # The conversation was unloaded for the move and is still on disk.
                await self._activate(unit.root_session_id)
            return None
        removed.update(unit.session_ids)
        self._forget(manifest, action="archived" if pack else "deleted")
        if not pack:
            await self._clear_runtime_data(manifest)
        return manifest

    async def _activate(self, session_id: str) -> None:
        try:
            await session_action_activate_main_session(self._session_mgr, session_id, principal=OPERATOR)
        except Exception:
            logger.warning("主会话未能重新就绪，重启后恢复: %s", session_id, exc_info=True)

    async def _delete_expired_archives(self, group: str, cutoff: datetime, result: dict[str, Any]) -> None:
        archives = await asyncio.to_thread(list_archives, self._archive_dir)
        expired = [meta for meta in archives
                   if meta.get("kind") == group
                   and (last_active := parse_timestamp(meta.get("last_active_at"))) is not None
                   and last_active <= cutoff]
        for meta in expired[:UNITS_PER_ACTION]:
            self._ensure_pass_may_continue()
            try:
                await self._delete_archive(str(meta["unit_id"]))
                result["deleted"] += 1
            except Exception:
                logger.exception("归档包删除失败: %s", meta.get("unit_id"))
                result["errors"] += 1

    async def _delete_archive(self, unit_id: str) -> dict[str, Any]:
        manifest = await asyncio.to_thread(delete_archived_unit, unit_id, archive_dir=self._archive_dir)
        await self._clear_runtime_data(manifest)
        return manifest

    async def _clear_runtime_data(self, manifest: dict[str, Any]) -> None:
        """Remove what a deleted unit leaves outside its JSON files."""
        threads = manifest.get("checkpoint_threads") or []
        if threads:
            try:
                from src.agent.checkpoint_storage import require_checkpoint_available

                saver = await require_checkpoint_available()
                if saver is not None:
                    for thread in threads:
                        await saver.adelete_thread(thread)
            except Exception:
                logger.warning("已删除单元的检查点未能清理: %s", manifest.get("unit_id"), exc_info=True)
        workspaces = getattr(self._session_mgr, "_workspace_manager", None)
        if workspaces is not None:
            for session_id in manifest.get("sub_session_ids") or []:
                try:
                    workspaces.cleanup_workspace(session_id)
                except Exception:
                    logger.warning("已删除会话的工作目录未能清理: %s", session_id, exc_info=True)
        from src.core.execution.resolver import execution_environment_for_target

        worktree_root = self._data_dir / "worktrees"
        # 清单里的会话已经卸下，这里没有会话对象，只能按会话编号在本机清理 worktree。
        environment = execution_environment_for_target(
            "local", workspace_path=str(worktree_root),
        )
        for session_id in manifest.get("session_ids") or []:
            try:
                await environment.remove_worktree(worktree_root, session_id)
            except Exception:
                logger.warning("已删除会话的 worktree 未能清理: %s", session_id, exc_info=True)

    def _forget(self, manifest: dict[str, Any], *, action: str) -> None:
        session_ids = manifest.get("session_ids") or []
        self._session_mgr.forget_removed_sessions(session_ids)
        self._emit_session_updates(manifest, action)

    def _emit_session_updates(self, manifest: dict[str, Any], action: str) -> None:
        # One event per conversation root keeps a large pass from flooding clients.
        from src.agent.session_lifecycle import _try_emit_event

        subs = set(manifest.get("sub_session_ids") or [])
        for session_id in manifest.get("session_ids") or []:
            if session_id not in subs:
                _try_emit_event({"type": "session_update", "action": action, "session_id": session_id})

    def _write_last_run(self, result: dict[str, Any]) -> None:
        try:
            atomic_write_json(self._archive_dir / "last-run.json", result)
        except OSError:
            logger.warning("存储自动管理结果未能写入", exc_info=True)

    def _read_last_run(self) -> dict[str, Any] | None:
        try:
            data = json.loads((self._archive_dir / "last-run.json").read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    async def archives_page(self, *, offset: int, limit: int) -> dict[str, Any]:
        if self._archives is None:
            self._archives = await asyncio.to_thread(list_archives, self._archive_dir)
        archives = self._archives
        end = offset + limit
        return {
            "items": archives[offset:end],
            "total": len(archives),
            "total_bytes": sum(int(meta.get("archive_bytes") or 0) for meta in archives),
            "next_offset": end if end < len(archives) else None,
            "last_run": await asyncio.to_thread(self._read_last_run),
        }

    async def restore(self, unit_id: str) -> dict[str, Any]:
        async with self._lock:
            manifest = await asyncio.to_thread(
                restore_unit, unit_id, data_dir=self._data_dir, archive_dir=self._archive_dir)
            self._archives = None
            self._session_mgr.adopt_restored_sessions(manifest.get("session_ids") or [])
            if manifest.get("kind") == "chat":
                # Without this the conversation would only accept a turn after a restart.
                await self._activate(str(manifest.get("root_session_id") or ""))
            self._emit_session_updates(manifest, "restored")
            return manifest

    async def delete(self, unit_id: str) -> dict[str, Any]:
        async with self._lock:
            manifest = await self._delete_archive(unit_id)
            self._archives = None
            return manifest
