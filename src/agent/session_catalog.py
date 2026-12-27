"""轻量会话目录。

只保存列表和树结构所需的摘要字段，避免服务启动时把完整消息历史、
LangChain 消息对象和 Graph 一并常驻内存。
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.agent.session import AgentSession

logger = logging.getLogger(__name__)

_TERMINAL_STATUSES = {"completed", "error", "stopped", "cancelled"}
_COLD_CONVERSATION_PROFILES = {
    "historical_conversation",
}
FIRST_MESSAGE_LIMIT = 60


def message_line(entry: dict[str, Any]) -> str:
    """What a user message says on one line, with files and references shown by name."""
    content = entry.get("content")
    text = content if isinstance(content, str) else ""
    for item in entry.get("attachments") or ():
        shown = item.get("reference_text") or item.get("absolute_path")
        if shown and item.get("name"):
            text = text.replace(shown, f"@{item['name']}" if item.get("reference_text") else item["name"])
    return " ".join(text.split())


def session_view_metadata(
    model_id: Any,
    model_params: Any,
    last_error: Any,
) -> tuple[str | None, str | None, dict[str, str] | None]:
    """模型、思考档位，以及只含 code 和 message 的最近错误。

    工具返回用这三项。目录摘要和 get_summary 不带出它们。
    """
    model = model_id if isinstance(model_id, str) and model_id else None
    effort = None
    if isinstance(model_params, dict):
        raw_effort = model_params.get("reasoning_effort")
        if isinstance(raw_effort, str) and raw_effort:
            effort = raw_effort
    public_error = None
    if isinstance(last_error, dict):
        code = last_error.get("code")
        message = last_error.get("message")
        if isinstance(code, str) and code and isinstance(message, str) and message:
            public_error = {"code": code, "message": message}
    return model, effort, public_error


def display_title(custom_title: Any, auto_title: Any, task_description: Any, record: Any) -> str:
    """The title a list shows: the user's own, else the automatic one, else the task the session started
    with, else how its first message begins."""
    for title in (custom_title, auto_title, task_description):
        if isinstance(title, str) and title:
            return title
    for entry in record if isinstance(record, list) else ():
        if isinstance(entry, dict) and entry.get("type") == "user" and (line := message_line(entry)):
            return line if len(line) <= FIRST_MESSAGE_LIMIT else f"{line[:FIRST_MESSAGE_LIMIT].rstrip()}…"
    return ""


def normalize_worktree_data(raw: Any) -> dict[str, str] | None:
    """规范化会话文件中的 worktree 字段；缺损时返回 None。"""
    if not isinstance(raw, dict):
        return None
    cleaned: dict[str, str] = {}
    for key in ("path", "branch", "base_commit", "repo_path"):
        value = raw.get(key)
        if not isinstance(value, str) or not value:
            return None
        cleaned[key] = value
    return cleaned


def compute_session_git_branch(
    workspace_mode: str | None,
    workspace_path: str | None,
    worktree: dict[str, str] | None,
) -> str | None:
    """仅 workspace_mode == 'worktree' 时计算当前分支；读不到时回退记录里的分支名。"""
    if workspace_mode != "worktree":
        return None
    from src.projects.store import read_git_branch

    folder = (worktree.get("path") if isinstance(worktree, dict) else None) or workspace_path
    if folder:
        branch = read_git_branch(folder)
        if branch:
            return branch
    if isinstance(worktree, dict):
        recorded = worktree.get("branch")
        if isinstance(recorded, str) and recorded:
            return recorded
    return None


def infer_runtime_scope(data: dict[str, Any]) -> str:
    """兼容旧 Session 文件，判断会话属于交互运行时还是 Workflow 运行时。"""
    explicit = data.get("runtime_scope")
    if explicit in {"interactive", "workflow"}:
        return explicit
    if data.get("session_type", "sub") == "sub" and data.get("workflow_id"):
        return "workflow"
    task = str(data.get("task_description") or "").lstrip()
    if data.get("session_type") == "main" and task.startswith("Workflow:"):
        return "workflow"
    return "interactive"


def _normalized_status(
    session_type: str,
    status: str,
    lifecycle_profile: str = "task",
) -> str:
    if (
        lifecycle_profile in _COLD_CONVERSATION_PROFILES
        and status in {"running", "streaming"}
    ):
        return "completed"
    if session_type == "main" and status == "streaming":
        return "running"
    if (
        session_type == "sub"
        and status in {"running", "streaming"}
        and lifecycle_profile not in _COLD_CONVERSATION_PROFILES
    ):
        return "error"
    return status


@dataclass(frozen=True)
class SessionMetadata:
    session_id: str
    session_type: str
    parent_id: str | None
    status: str
    task: str
    message_count: int
    created_at: str
    updated_at: str
    last_message: str
    agent_type: str
    runtime_scope: str
    persisted_status: str
    workspace_path: str | None = None
    workflow_id: str | None = None
    task_id: str | None = None
    node_id: str | None = None
    lifecycle_profile: str = "task"
    resource_owner: str = ""
    external_ref: str = ""
    scope_hash: str = ""
    checkpoint_origin: dict = field(default_factory=dict)
    checkpoint_restricted: bool = False
    model_id: str | None = None
    model_params: dict[str, Any] = field(default_factory=dict)
    runtime_kind: str = "native"
    external_session_id: str | None = None
    runtime_label: str | None = None
    runtime_has_history: bool = False
    runtime_terminated: bool = False
    origin_session_id: str | None = None
    origin_depth: int = 0
    project_id: str | None = None
    workspace_mode: str | None = None
    worktree: dict[str, str] | None = None
    has_pending_input: bool = False
    awaiting_reply: bool = False
    # False for entries built from the session index, which stores no model
    # selection or orchestration origin/project/worktree fields; readers refresh
    # the entry from its file first.
    model_fields_loaded: bool = True
    # Appended for the session view tools. to_summary() does not project them.
    model: str | None = None
    reasoning_effort: str | None = None
    last_error: dict[str, str] | None = None

    @classmethod
    def from_index_row(cls, row: dict[str, Any]) -> "SessionMetadata":
        """Build metadata from one ``public_session`` row of the session index."""
        session_type = str(row.get("session_type") or "sub")
        persisted_status = str(row.get("status") or "completed")
        lifecycle_profile = str(row.get("lifecycle_profile") or "task")
        restricted = bool(row.get("checkpoint_restricted"))
        origin = row.get("checkpoint_origin")

        def optional(key: str) -> str | None:
            value = row.get(key)
            return str(value) if value else None

        return cls(
            session_id=str(row["session_id"]),
            session_type=session_type,
            parent_id=optional("parent_id"),
            status=_normalized_status(session_type, persisted_status, lifecycle_profile),
            task=str(row.get("title") or "")[:100],
            message_count=int(row.get("message_count") or 0),
            created_at=str(row.get("created_at") or ""),
            updated_at=str(row.get("updated_at") or ""),
            last_message=str(row.get("preview") or "")[:200],
            agent_type=str(row.get("agent_type") or "default"),
            runtime_scope=str(row.get("runtime_scope") or "interactive"),
            persisted_status=persisted_status,
            workspace_path=optional("workspace_path"),
            workflow_id=optional("workflow_id"),
            task_id=optional("task_id"),
            node_id=optional("node_id"),
            lifecycle_profile=lifecycle_profile,
            resource_owner=str(row.get("resource_owner") or ""),
            external_ref=str(row.get("external_ref") or ""),
            scope_hash=str(row.get("scope_hash") or ""),
            checkpoint_origin=dict(origin) if isinstance(origin, dict) and not restricted else {},
            checkpoint_restricted=restricted,
            model_fields_loaded=False,
        )

    @classmethod
    def from_data(cls, data: dict[str, Any], *, fallback_id: str = "") -> "SessionMetadata":
        record = data.get("record")
        messages = record if isinstance(record, list) else []
        message_count = sum(
            1 for message in messages
            if isinstance(message, dict)
            and message.get("type") not in {"system_prompt", "compression_divider"}
        )
        last_message = ""
        for message in reversed(messages):
            if not isinstance(message, dict) or message.get("type") != "assistant":
                continue
            content = message.get("content")
            last_message = str(content)[:200] if content is not None else ""
            break

        session_type = str(data.get("session_type") or "sub")
        persisted_status = str(data.get("status") or "completed")
        lifecycle_profile = str(data.get("lifecycle_profile") or "task")
        status = _normalized_status(
            session_type,
            persisted_status,
            lifecycle_profile,
        )
        from src.agent.checkpoint_branch_access import generic_branch_visible, origin_summary
        from types import SimpleNamespace
        access = SimpleNamespace(**{**data, "session_checkpoint": data.get("session_checkpoint"), "record": messages,
            "runtime_scope": infer_runtime_scope(data), "resource_owner": data.get("resource_owner", ""),
            "lifecycle_profile": lifecycle_profile, "scope_hash": data.get("scope_hash", ""),
            "workflow_id": data.get("workflow_id"), "task_id": data.get("task_id"), "node_id": data.get("node_id")})
        restricted = not generic_branch_visible(access)
        from src.cli_agent.capabilities import normalize_runtime_kind
        from src.session_runtime.availability import legacy_context_has_history
        kind = normalize_runtime_kind(data.get("runtime_kind"))
        runtime_label = data.get("runtime_label")
        external_id = data.get("external_session_id")
        failed_turn = data.get("failed_turn")
        runtime_has_history = kind != "native" and (
            message_count > 0 or any(
                isinstance(message, dict) and message.get("role") in {"user", "assistant", "tool"}
                for message in data.get("messages") or ()
            ) or legacy_context_has_history(data) or (
                isinstance(failed_turn, dict) and bool(failed_turn.get("provider_turn_id"))
            )
        )
        raw_origin_id = data.get("origin_session_id")
        origin_session_id = raw_origin_id if isinstance(raw_origin_id, str) and raw_origin_id else None
        raw_origin_depth = data.get("origin_depth")
        origin_depth = (
            raw_origin_depth
            if isinstance(raw_origin_depth, int) and not isinstance(raw_origin_depth, bool) and raw_origin_depth >= 0
            else 0
        )
        raw_project_id = data.get("project_id")
        project_id = raw_project_id if isinstance(raw_project_id, str) and raw_project_id else None
        raw_workspace_mode = data.get("workspace_mode")
        workspace_mode = raw_workspace_mode if raw_workspace_mode in {"shared", "worktree"} else None
        worktree = normalize_worktree_data(data.get("worktree"))
        from src.core.user_input_manager import has_pending_input
        pending_input_flag = has_pending_input(data)
        awaiting_reply_flag = data.get("awaiting_reply") is True
        chosen_model = data.get("model_id")
        chosen_params = dict(data.get("model_params") or {})
        view_model, view_effort, view_error = session_view_metadata(
            chosen_model, chosen_params, data.get("last_error"),
        )
        return cls(
            session_id=str(data.get("session_id") or fallback_id),
            session_type=session_type,
            parent_id=data.get("parent_id"),
            status=status,
            task=display_title(
                data.get("custom_title"), data.get("auto_title"), data.get("task_description"), messages,
            )[:100],
            message_count=message_count,
            created_at=str(data.get("created_at") or ""),
            updated_at=str(data.get("updated_at") or ""),
            last_message=last_message,
            agent_type=str(data.get("agent_type") or "default"),
            runtime_scope=infer_runtime_scope(data),
            persisted_status=persisted_status,
            workspace_path=data.get("workspace_path"),
            workflow_id=data.get("workflow_id"),
            task_id=data.get("task_id"),
            node_id=data.get("node_id"),
            lifecycle_profile=lifecycle_profile,
            resource_owner=str(data.get("resource_owner") or ""),
            external_ref=str(data.get("external_ref") or ""),
            scope_hash=str(data.get("scope_hash") or ""),
            checkpoint_origin=origin_summary(access) if not restricted else {},
            checkpoint_restricted=restricted,
            model_id=chosen_model,
            model_params=chosen_params,
            runtime_kind=kind,
            external_session_id=external_id if isinstance(external_id, str) and external_id else None,
            runtime_label=runtime_label if isinstance(runtime_label, str) else None,
            runtime_has_history=runtime_has_history,
            runtime_terminated=kind != "native" and data.get("runtime_terminated") is True,
            origin_session_id=origin_session_id,
            origin_depth=origin_depth,
            project_id=project_id,
            workspace_mode=workspace_mode,
            worktree=worktree,
            has_pending_input=pending_input_flag,
            awaiting_reply=awaiting_reply_flag,
            model=view_model,
            reasoning_effort=view_effort,
            last_error=view_error,
        )

    @classmethod
    def from_session(cls, session: "AgentSession") -> "SessionMetadata":
        summary = session.get_summary()
        from src.core.user_input_manager import has_pending_input
        has_pending_input_session = has_pending_input(session)
        view_model, view_effort, view_error = session_view_metadata(
            getattr(session, "model_id", None), getattr(session, "model_params", None),
            getattr(session, "last_error", None),
        )
        return cls(
            session_id=session.session_id,
            session_type=session.session_type,
            parent_id=session.parent_id,
            status=session.status,
            task=summary.get("task", ""),
            message_count=int(summary.get("message_count", 0)),
            created_at=session.created_at,
            updated_at=session.updated_at,
            last_message=summary.get("last_message", ""),
            agent_type=session.agent_type,
            runtime_scope=getattr(session, "runtime_scope", "interactive"),
            persisted_status=session.status,
            workspace_path=session.workspace_path,
            workflow_id=session.workflow_id,
            task_id=session.task_id,
            node_id=session.node_id or None,
            lifecycle_profile=getattr(session, "lifecycle_profile", "task"),
            resource_owner=getattr(session, "resource_owner", ""),
            external_ref=getattr(session, "external_ref", ""),
            scope_hash=getattr(session, "scope_hash", ""),
            checkpoint_origin={key: value for key, value in summary.items() if key in {
                "source_session_id", "source_message_id", "root_session_id", "origin_kind", "affects_origin_task", "source_task_id", "source_cron_job_id", "independent_history", "origin_label"}},
            checkpoint_restricted=bool(summary.get("_checkpoint_restricted")),
            model_id=getattr(session, "model_id", None),
            model_params=dict(getattr(session, "model_params", None) or {}),
            runtime_kind=getattr(session, "runtime_kind", "native"),
            external_session_id=getattr(session, "external_session_id", None) or None,
            runtime_label=getattr(session, "runtime_label", None),
            runtime_terminated=getattr(session, "runtime_terminated", False),
            runtime_has_history=bool(
                summary.get("message_count") or getattr(session, "runtime_has_history", False)
                or (getattr(session, "failed_turn", None) or {}).get("provider_turn_id")
            ),
            origin_session_id=getattr(session, "origin_session_id", None),
            origin_depth=int(getattr(session, "origin_depth", 0) or 0),
            project_id=getattr(session, "project_id", None),
            workspace_mode=getattr(session, "workspace_mode", None),
            worktree=normalize_worktree_data(getattr(session, "worktree", None)),
            has_pending_input=bool(has_pending_input_session),
            awaiting_reply=getattr(session, "awaiting_reply", False) is True,
            model=view_model,
            reasoning_effort=view_effort,
            last_error=view_error,
        )

    def to_summary(self) -> dict[str, Any]:
        derived_status = (
            "awaiting_input"
            if (self.has_pending_input or self.awaiting_reply)
            else self.status
        )
        summary: dict[str, Any] = {
            "session_id": self.session_id,
            "type": self.session_type,
            "parent_id": self.parent_id,
            "status": derived_status,
            "task": self.task,
            "message_count": self.message_count,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_message": self.last_message,
            "agent_type": self.agent_type,
            "runtime_scope": self.runtime_scope,
            "lifecycle_profile": self.lifecycle_profile,
            "resource_owner": self.resource_owner,
            "runtime_kind": self.runtime_kind,
            "origin_session_id": self.origin_session_id,
            "origin_depth": self.origin_depth,
            "project_id": self.project_id,
            "workspace_mode": self.workspace_mode,
            "git_branch": compute_session_git_branch(
                self.workspace_mode, self.workspace_path, self.worktree,
            ),
        }
        if derived_status == "awaiting_input":
            summary["status_label"] = "等待回答"
        if self.external_session_id:
            summary["external_session_id"] = self.external_session_id
        for key in ("workspace_path", "workflow_id", "task_id", "node_id"):
            value = getattr(self, key)
            if value:
                summary[key] = value
        summary.update(self.checkpoint_origin)
        if self.checkpoint_restricted:
            summary["_checkpoint_restricted"] = True
        return summary


class SessionCatalog:
    """Session JSON 的进程内轻量索引。"""

    def __init__(self) -> None:
        self._entries: dict[str, SessionMetadata] = {}

    def scan(self, sessions_dir: Path) -> dict[str, int]:
        self._entries.clear()
        scanned = 0
        errors = 0
        if not sessions_dir.exists():
            return {"scanned": scanned, "errors": errors}
        for file_path in sorted(sessions_dir.glob("*.json")):
            try:
                with file_path.open("r", encoding="utf-8") as file:
                    data = json.load(file)
                if not isinstance(data, dict):
                    raise ValueError("session 文件必须是对象")
                metadata = SessionMetadata.from_data(data, fallback_id=file_path.stem)
                if metadata.session_id != file_path.stem:
                    raise ValueError("session_id 与文件名不一致")
                self._entries[metadata.session_id] = metadata
                scanned += 1
            except (OSError, UnicodeError, ValueError, TypeError, json.JSONDecodeError) as exc:
                errors += 1
                logger.error("索引 session %s 失败: %s", file_path.stem, exc)
        return {"scanned": scanned, "errors": errors}

    def hydrate_from_index(self, store: Any, *, page_limit: int = 1000) -> dict[str, int]:
        """Rebuild the catalog from the session index without opening session files.

        Entries replace the current catalog only after every page succeeded, so
        a failure leaves the previous contents for the caller's fallback. Rows
        whose source is not healthy (unreadable or removed files) are skipped,
        exactly as ``scan`` skips a file it cannot parse.
        """
        from src.session_index.models import IndexIncomplete

        entries: dict[str, SessionMetadata] = {}
        scanned = errors = skipped = 0
        cursor: str | None = None
        while True:
            page = store.list_sessions(limit=page_limit, cursor=cursor)
            pending = page.get("pending") or {}
            if (pending.get("has_more") or pending.get("unknown")
                    or "session" in (pending.get("source_kinds") or ())):
                raise IndexIncomplete("session", "pending")
            for row in page["items"]:
                if row.get("source_state") != "ready":
                    skipped += 1
                    continue
                try:
                    metadata = SessionMetadata.from_index_row(row)
                except (KeyError, TypeError, ValueError) as exc:
                    errors += 1
                    logger.error("索引行 %s 无法装载: %s", row.get("session_id"), exc)
                    continue
                entries[metadata.session_id] = metadata
                scanned += 1
            cursor = page.get("next_cursor")
            if cursor is None:
                break
        self._entries = entries
        return {"scanned": scanned, "errors": errors, "skipped": skipped}

    def refresh(self, sessions_dir: Path, session_id: str) -> bool:
        """Refresh one externally-written Session without rescanning the catalog."""
        if not session_id or Path(session_id).name != session_id:
            return False
        file_path = sessions_dir / f"{session_id}.json"
        try:
            with file_path.open("r", encoding="utf-8") as file:
                data = json.load(file)
            if not isinstance(data, dict):
                raise ValueError("session 文件必须是对象")
            metadata = SessionMetadata.from_data(data, fallback_id=session_id)
            if metadata.session_id != session_id:
                raise ValueError("session_id 与文件名不一致")
            self._entries[session_id] = metadata
            return True
        except FileNotFoundError:
            self._entries.pop(session_id, None)
            return False
        except (OSError, UnicodeError, ValueError, TypeError, json.JSONDecodeError) as exc:
            logger.warning("刷新外部 session %s 失败: %s", session_id, exc)
            return False

    def upsert_session(self, session: "AgentSession") -> None:
        self._entries[session.session_id] = SessionMetadata.from_session(session)

    def get(self, session_id: str) -> SessionMetadata | None:
        return self._entries.get(session_id)

    def remove(self, session_id: str) -> None:
        self._entries.pop(session_id, None)

    def prune_terminal_workflow_history(
        self,
        sessions_dir: Path,
        *,
        max_entries: int,
        protected_session_ids: Collection[str],
        can_delete: Callable[[SessionMetadata], bool],
    ) -> dict[str, Any]:
        """Inspect historical candidates without deleting persisted sessions.

        Keep this legacy entry point safe for startup and final-detach callers.
        A zero history limit used to delete every candidate; no configured limit
        now authorizes automatic historical data deletion.
        """
        protected = set(protected_session_ids)
        candidates = [
            metadata
            for metadata in self._entries.values()
            if metadata.session_id not in protected
            and metadata.runtime_scope == "workflow"
            and metadata.persisted_status in _TERMINAL_STATUSES
            and can_delete(metadata)
        ]
        return {
            "eligible": len(candidates),
            "deleted": [],
            "deleted_bytes": 0,
            "errors": 0,
        }

    def values(self) -> list[SessionMetadata]:
        return list(self._entries.values())

    def __len__(self) -> int:
        return len(self._entries)
