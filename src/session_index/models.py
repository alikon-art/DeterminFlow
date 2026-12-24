"""Small, deterministic index values; full histories remain in source JSON."""

from __future__ import annotations

import base64
import binascii
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any


TITLE_LIMIT = 200
PREVIEW_LIMIT = 500
ERROR_LIMIT = 500
SOURCE_HASH_KIND = "canonical-json-utf8-sha256"
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class SessionIndexError(RuntimeError):
    """A projection cannot currently be used; source data remains authoritative."""


class IndexNotInitialized(SessionIndexError):
    """Explicit initialization is required before using this database."""


class DataRootMismatch(SessionIndexError):
    """The database is bound to a different or unverifiable durable data root."""


class IndexIncomplete(SessionIndexError):
    """An absent projection row is unknown until its source class is covered."""

    def __init__(self, source_kind: str, state: str):
        self.source_kind = source_kind
        self.state = state
        self.complete = False
        super().__init__(f"{source_kind} index is incomplete ({state}); absence is unknown")


def utc_microseconds(value: Any) -> int | None:
    """Normalize ISO dates exactly; absent/invalid dates remain unknown.

Legacy naive dates are interpreted as UTC. Never use import/rebuild time as
business updated_at, including for missing or malformed values.
"""
    if not isinstance(value, str) or not value:
        return None
    try:
        date = datetime.fromisoformat(value.replace("Z", "+00:00"))
        date = date.replace(tzinfo=timezone.utc) if date.tzinfo is None else date
        delta = date.astimezone(timezone.utc) - EPOCH
        return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
    except (ValueError, OverflowError):
        return None


def iso_timestamp(value: int | None) -> str | None:
    if value is None:
        return None
    return (EPOCH + timedelta(microseconds=value)).isoformat(timespec="microseconds")


def now_microseconds() -> int:
    delta = datetime.now(timezone.utc) - EPOCH
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def revision_number(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("source_revision must be a nonnegative integer")
    if value > 9_223_372_036_854_775_807:
        raise ValueError("source_revision exceeds database integer range")
    return value


def identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 512 or "\x00" in value:
        raise ValueError(f"invalid {name}")
    return value


def source_relative_path(path: Path, data_dir: Path) -> str:
    try:
        relative = Path(path).expanduser().resolve().relative_to(data_dir)
    except (ValueError, OSError):
        raise ValueError("source_path must stay within the configured data root") from None
    if not relative.parts:
        raise ValueError("source_path must name a source file")
    return relative.as_posix()


def source_fingerprint(data: dict) -> tuple[int, str]:
    """Hash canonical committed JSON values, independent of file indentation.

    The size is the canonical UTF-8 payload size, not filesystem stat size.
    Normal sync already parsed the committed source, so no second file read
    is needed. This never stores source message bodies in the index.
    """
    digest, size = hashlib.sha256(), 0
    encoder = json.JSONEncoder(ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    for part in encoder.iterencode(data):
        encoded = part.encode("utf-8")
        digest.update(encoded)
        size += len(encoded)
    return size, digest.hexdigest()


def session_projection(data: dict, *, source_path: str, source_revision: int) -> dict:
    if not isinstance(data, dict):
        raise ValueError("session source must be an object")
    session_id = identifier(data.get("session_id"), "session_id")
    messages = data.get("record")
    messages = messages if isinstance(messages, list) else []
    preview = ""
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("type") == "assistant":
            content = message.get("content")
            preview = content[:PREVIEW_LIMIT] if isinstance(content, str) else ""
            break
    from src.agent.session_catalog import display_title

    scope = data.get("runtime_scope")
    session_type = str(data.get("session_type") or "sub")
    if scope not in {"interactive", "workflow"}:
        scope = "workflow" if (
            (session_type == "sub" and data.get("workflow_id"))
            or (session_type == "main" and str(data.get("task_description") or "").lstrip().startswith("Workflow:"))
        ) else "interactive"
    values = {
        "session_id": session_id,
        "session_type": session_type,
        "runtime_scope": scope,
        "title": display_title(
            data.get("custom_title"), data.get("auto_title"), data.get("task_description"), messages,
        )[:TITLE_LIMIT],
        "preview": preview,
        "status": str(data.get("status") or "completed"),
        "message_count": sum(
            isinstance(item, dict) and item.get("type") not in {"system_prompt", "compression_divider"}
            for item in messages
        ),
        "created_at_us": utc_microseconds(data.get("created_at")),
        "updated_at_us": utc_microseconds(data.get("updated_at")),
        "source_revision": revision_number(source_revision),
        "source_path": source_path,
        "source_state": "ready",
        "source_error": "",
        "indexed_at_us": now_microseconds(),
    }
    values["source_size_bytes"] = None
    values["source_hash"] = source_fingerprint(data)[1]
    for key in (
        "resource_owner", "scope_hash", "parent_id", "agent_type", "lifecycle_profile",
        "workflow_id", "task_id", "node_id", "workspace_path", "external_ref",
    ):
        value = data.get(key)
        values[key] = str(value) if value is not None else ""
    values["agent_type"] = str(data.get("agent_type") or "default")
    values["lifecycle_profile"] = str(data.get("lifecycle_profile") or "task")
    checkpoint = data.get("session_checkpoint")
    checkpoint = checkpoint if isinstance(checkpoint, dict) else {}
    for field, source_key in (("checkpoint_thread_id", "thread_id"), ("checkpoint_turn_id", "turn_id"),
                              ("result_saved_turn_id", "result_saved_turn_id")):
        value = checkpoint.get(source_key)
        values[field] = value if isinstance(value, str) else ""
    from src.agent.checkpoint_branch_access import generic_branch_visible, origin_summary

    access = SimpleNamespace(**{
        **data, "record": messages, "runtime_scope": scope,
        "resource_owner": values["resource_owner"], "lifecycle_profile": values["lifecycle_profile"],
        "scope_hash": values["scope_hash"], "workflow_id": values["workflow_id"],
        "task_id": values["task_id"], "node_id": values["node_id"],
    })
    restricted = not generic_branch_visible(access)
    values["checkpoint_restricted"] = int(restricted)
    values["checkpoint_origin"] = json.dumps(origin_summary(access) if not restricted else {}, ensure_ascii=False)
    return values


def public_session(row: Any) -> dict:
    result = dict(row)
    result["source_hash_kind"] = SOURCE_HASH_KIND
    for key in ("created_at", "updated_at", "indexed_at"):
        result[key] = iso_timestamp(result[f"{key}_us"])
    from src.agent.checkpoint_branch_access import UNSUPPORTED_SESSION_PROFILE

    # An index built before this edition may still list these sessions as open.
    result["checkpoint_restricted"] = (bool(result["checkpoint_restricted"])
                                       or result["lifecycle_profile"] == UNSUPPORTED_SESSION_PROFILE)
    result["checkpoint_origin"] = json.loads(result["checkpoint_origin"])
    result.update(result["checkpoint_origin"])
    if result["checkpoint_restricted"]:
        result["_checkpoint_restricted"] = True
    return result


def encode_cursor(updated_at_us: int | None, session_id: str, context: str) -> str:
    payload = json.dumps([updated_at_us, session_id, context], separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(payload).decode().rstrip("=")


def decode_cursor(cursor: str, context: str) -> tuple[int | None, str]:
    try:
        if not isinstance(cursor, str) or len(cursor) > 2048:
            raise ValueError
        data = json.loads(base64.b64decode(cursor + "=" * (-len(cursor) % 4), altchars=b"-_", validate=True))
        if not isinstance(data, list) or len(data) != 3 or data[2] != context:
            raise ValueError
        stamp, session_id, _ = data
        if stamp is not None and (type(stamp) is not int or not -(2**63) <= stamp < 2**63):
            raise ValueError
        return stamp, identifier(session_id, "cursor session_id")
    except (ValueError, TypeError, binascii.Error, UnicodeError):
        raise ValueError("invalid session index cursor") from None
