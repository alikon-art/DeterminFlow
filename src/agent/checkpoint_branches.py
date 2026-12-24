"""Linear Session history; edited inputs fork through the existing manager."""
from __future__ import annotations

from copy import deepcopy

from src.core.turn_inputs import is_steer_entry, is_turn_start_entry


class CheckpointBranchError(RuntimeError):
    status_code = 409
    code = "checkpoint_branch_unavailable"

    def __init__(self, message, *, code=None, status_code=None, **fields):
        super().__init__(message)
        if code:
            self.code = code
        if status_code:
            self.status_code = status_code
        self.fields = fields


def branch_error(message, **kwargs):
    return CheckpointBranchError(message, **kwargs)


def message_id_number(value):
    if isinstance(value, str) and value.startswith("msg_") and value[4:].isdecimal():
        try:
            return int(value[4:])
        except ValueError:
            pass
    return None


def validate_branches(session):
    """Do not silently flatten development-only multi-branch data."""
    ref = getattr(session, "session_checkpoint", None) or {}
    branches = ref.get("branches")
    if branches is not None:
        if (not isinstance(branches, dict) or len(branches) != 1
                or ref.get("branch_id") not in branches
                or not isinstance(branches[ref["branch_id"]], dict)
                or branches[ref["branch_id"]].get("parent") is not None):
            raise branch_error("旧开发版多分支会话需单独导出，原数据保持不变",
                               code="legacy_checkpoint_branches_unsupported")
    return branches


class SessionBranchMixin:
    def assert_checkpoint_history_complete(self):
        validate_branches(self)

    async def _branch_fork_point(self, message_id=None, user_index=None):
        from src.agent.checkpoint_branch_access import validate_origin
        validate_branches(self)
        users = [entry for entry in self.record if is_turn_start_entry(entry)]
        if message_id is None and type(user_index) is int and 1 <= user_index <= len(users):
            message_id = users[user_index - 1].get("id")
        target = next((entry for entry in users if entry.get("id") == message_id), None)
        if target is None:
            if any(entry.get("id") == message_id and is_steer_entry(entry) for entry in self.record):
                raise branch_error("追加消息不能作为历史分叉的切点", code="invalid_message_type", status_code=400)
            raise branch_error("未找到用户消息", code="message_not_found", status_code=404)
        index = self.record.index(target)
        validate_origin(self)
        return target, deepcopy(self.record[:index])

    async def fork_checkpoint_branch(self, message_id=None, new_content=None, event_callback=None,
                                     *, user_index=None):
        # The manager is the authoritative entry for ownership, Task routing,
        # and creation of a new SID. Never mutate this Session's history.
        from src.session_runtime.availability import reject_operation
        reject_operation(self, "CLI 会话尚未挂接，无法创建历史分叉")
        await self._branch_fork_point(message_id, user_index)
        manager = getattr(self, "_checkpoint_manager", None)
        if manager is None:
            raise branch_error("历史分叉必须通过 SessionManager 的授权入口")
        return await manager.fork_session_checkpoint(self.session_id, message_id, new_content,
            event_callback=event_callback, user_index=user_index)

    async def checkpoint_history(self, branch_id=None):
        from src.agent.checkpoint_branch_access import assert_branch_entry
        from src.agent.checkpoint_turns import result_saved
        from src.agent.session_checkpoint import checkpoint_enabled
        assert_branch_entry(self)
        if branch_id is not None:
            raise branch_error("同 SID 分支已取消，请打开同源会话", code="session_branch_switch_removed", status_code=410)
        checkpoints = []
        ref = self.session_checkpoint or {}
        if checkpoint_enabled(self) and ref.get("thread_id") and not result_saved(self):
            from src.agent.checkpoint_storage import require_checkpoint_available
            saver = await require_checkpoint_available()
            checkpoints = [{"checkpoint_id": item.checkpoint["id"]} async for item in saver.alist(self._checkpoint_config())]
        return {"session_id": self.session_id, "turn_id": ref.get("turn_id"), "checkpoints": checkpoints,
                "inputs": [{"message_id": entry.get("id")} for entry in self.record if is_turn_start_entry(entry)]}

    async def checkpoint_branches(self):
        manager = getattr(self, "_checkpoint_manager", None)
        if manager is None:
            raise branch_error("请通过 SessionManager 查询同源会话")
        return await manager.related_sessions(self.session_id)

    async def switch_checkpoint_branch(self, target_session_id):
        manager = getattr(self, "_checkpoint_manager", None)
        if manager is None:
            raise branch_error("请通过 SessionManager 打开同源会话")
        return await manager.open_related_session(self.session_id, target_session_id)
