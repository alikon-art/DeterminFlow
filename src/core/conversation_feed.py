"""Shared conversation revisioning, active-stream draft, and snapshot assembly."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from typing import Any
import uuid

from src.core.utils import is_visible_to_frontend


def _server_utc_timestamp() -> str:
    """返回服务端当前 UTC 时间。格式是 ISO 8601，毫秒截断，后缀为 Z。"""
    current = datetime.now(timezone.utc)
    return (
        current.strftime("%Y-%m-%dT%H:%M:%S.")
        + f"{current.microsecond // 1000:03d}Z"
    )


REVISIONED_EVENT_TYPES: frozenset[str] = frozenset({
    "steer_delivered",
    "steer_returned",
    "input_receipt",
    "stream_start",
    "token",
    "reasoning_token",
    "tool_call_delta",
    "tool_start",
    "tool_end",
    "model_retry",
    "stream_end",
    "chain_end",
    "error",
    "llm_usage",
})


def truncate_retry_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按线协议规则从尾部弹出未定型段：text、reasoning、status=='building' 的 tool。

    遇到非 building 的 tool 段（running/completed/failed/cancelled 等）或 steer 段即停止。
    纯函数，不原地修改入参列表。
    """
    result = list(segments)
    while result:
        last = result[-1]
        seg_type = last.get("type")
        if seg_type in {"text", "reasoning"}:
            result.pop()
            continue
        if seg_type == "tool":
            tool = last.get("tool")
            if isinstance(tool, dict) and tool.get("status") == "building":
                result.pop()
                continue
        break
    return result


class ConversationSequencer:
    """Per-process session revision counter and in-flight stream draft state."""

    def __init__(self) -> None:
        self._session_revisions: dict[str, int] = {}
        self._active_streams: dict[str, dict[str, Any]] = {}

    def get_session_revision(self, session_id: str) -> int:
        """返回会话在当前进程内最后应用的流事件 revision。"""
        return self._session_revisions.get(session_id, 0)

    def advance_session_revision(self, session_id: str) -> int:
        revision = self.get_session_revision(session_id) + 1
        self._session_revisions[session_id] = revision
        return revision

    def get_active_stream(self, session_id: str) -> dict[str, Any] | None:
        """返回可直接下发给客户端的活动生成草稿。"""
        stream = self._active_streams.get(session_id)
        if stream is None:
            return None
        return {
            "generation_id": stream["generation_id"],
            "revision": stream["revision"],
            "baseline_record_length": stream.get("baseline_record_length"),
            "started_at": stream["started_at"],
            "segments": deepcopy(stream["segments"]),
            "retry": deepcopy(stream.get("retry")),
        }

    def clear_session(self, session_id: str) -> None:
        """清除已终止或删除会话的进程内流恢复状态。"""
        self._active_streams.pop(session_id, None)
        self._session_revisions.pop(session_id, None)

    def apply(self, event: dict[str, Any]) -> None:
        """给事件分配 revision，并维护可供中途加入者恢复的活动草稿。"""
        session_id = str(event.get("session_id") or "")
        event_type = event.get("type", "")
        if (
            not session_id
            or event_type not in REVISIONED_EVENT_TYPES
            or (event_type == "error" and event.get("terminal") is False)
        ):
            return

        revision = self.advance_session_revision(session_id)
        event["revision"] = revision
        if event_type == "stream_start":
            generation_id = str(event.get("generation_id") or uuid.uuid4().hex)
            # 回合开始时间只认服务端当前 UTC，不采用事件里自带的 started_at。
            started_at = _server_utc_timestamp()
            stream = {
                "generation_id": generation_id,
                "revision": revision,
                "baseline_record_length": event.get("baseline_record_length"),
                "started_at": started_at,
                "segments": [],
                "tool_indices": {},
                "retry": None,
            }
            self._active_streams[session_id] = stream
            event["generation_id"] = generation_id
            event["started_at"] = started_at
            event["server_time"] = started_at
            return

        stream = self._active_streams.get(session_id)
        if stream is not None:
            stream["revision"] = revision
            event["generation_id"] = stream["generation_id"]
            self._update_stream_segments(stream, event)

        if event_type == "chain_end" or (
            event_type == "error" and event.get("terminal") is not False
        ):
            self._active_streams.pop(session_id, None)

    @staticmethod
    def _update_stream_segments(stream: dict[str, Any], event: dict[str, Any]) -> None:
        event_type = event.get("type", "")
        segments: list[dict[str, Any]] = stream["segments"]
        tool_indices: dict[int, int] = stream["tool_indices"]

        if event_type == "model_retry":
            if event.get("phase") == "waiting":
                if event.get("truncate") is True:
                    stream["segments"] = truncate_retry_segments(segments)
                    tool_indices.clear()
                stream["retry"] = {
                    "attempt": event.get("attempt"),
                    "delay_ms": event.get("delay_ms"),
                    "retry_at": event.get("retry_at"),
                    "reason": event.get("reason"),
                    "budget_remaining_ms": event.get("budget_remaining_ms"),
                }
            else:
                stream["retry"] = None
            return

        if event_type in {"stream_end", "chain_end"}:
            stream["retry"] = None
            return

        if event_type in {"token", "reasoning_token"}:
            segment_type = "text" if event_type == "token" else "reasoning"
            content = str(event.get("content") or "")
            if not content:
                return
            stream["retry"] = None
            if segments and segments[-1].get("type") == segment_type:
                segments[-1]["content"] += content
            else:
                segments.append({"type": segment_type, "content": content})
            return

        if event_type == "steer_delivered":
            segments.append({"type": "steer", "message": deepcopy(event["record_entry"])})
            return

        if event_type == "steer_returned":
            for index, segment in enumerate(segments):
                if segment["type"] == "steer" and segment["message"].get("id") == event["message_id"]:
                    segments.pop(index)
                    for tool_index, segment_index in tool_indices.items():
                        if segment_index > index:
                            tool_indices[tool_index] = segment_index - 1
                    break
            return
        if event_type == "tool_call_delta":
            stream["retry"] = None
            index = int(event.get("index", 0))
            segment_index = tool_indices.get(index)
            if segment_index is not None:
                previous_tool = segments[segment_index]["tool"]
                incoming_id = event.get("id")
                is_new_tool = previous_tool.get("status") != "building" or (
                    incoming_id
                    and previous_tool.get("id")
                    and incoming_id != previous_tool["id"]
                )
                if is_new_tool:
                    segment_index = None
            if segment_index is None:
                tool_id = str(event.get("id") or f"delta_{index}")
                segments.append({
                    "type": "tool",
                    "tool": {
                        "id": event.get("id"),
                        "run_id": tool_id,
                        "index": index,
                        "name": str(event.get("name") or ""),
                        "args": str(event.get("args_delta") or ""),
                        "status": "building",
                    },
                })
                tool_indices[index] = len(segments) - 1
                return

            tool = segments[segment_index]["tool"]
            if event.get("id"):
                tool["id"] = event["id"]
                tool["run_id"] = event["id"]
            if event.get("name"):
                tool["name"] = event["name"]
            tool["args"] += str(event.get("args_delta") or "")
            return

        if event_type == "tool_start":
            index = int(event.get("index", -1))
            segment_index = tool_indices.get(index)
            args = event.get("args", {})
            args_text = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            tool = {
                "run_id": str(event.get("run_id") or f"tool_{index}"),
                "index": index,
                "name": str(event.get("name") or ""),
                "args": args_text,
                "status": "running",
            }
            if segment_index is None:
                segments.append({"type": "tool", "tool": tool})
                tool_indices[index] = len(segments) - 1
            else:
                existing_id = segments[segment_index]["tool"].get("id")
                if existing_id:
                    tool["id"] = existing_id
                segments[segment_index] = {"type": "tool", "tool": tool}
            return

        if event_type == "tool_end":
            run_id = str(event.get("run_id") or "")
            event_name = str(event.get("name") or "")
            raw_status = str(event.get("status") or "completed").lower()
            normalized_status = (
                "failed"
                if raw_status in {"error", "failed", "failure"}
                else "cancelled"
                if raw_status in {"cancelled", "canceled", "aborted"}
                else "completed"
            )
            result_text = str(event.get("result") or "")
            matched_tool: dict[str, Any] | None = None
            for segment in reversed(segments):
                if segment.get("type") != "tool":
                    continue
                tool = segment["tool"]
                if tool.get("run_id") == run_id or (run_id and tool.get("id") == run_id):
                    matched_tool = tool
                    break
            if matched_tool is None and event.get("index") is not None:
                seg_idx = tool_indices.get(int(event["index"]))
                if seg_idx is not None and 0 <= seg_idx < len(segments):
                    candidate = segments[seg_idx].get("tool")
                    if isinstance(candidate, dict) and candidate.get("status") == "building":
                        matched_tool = candidate
            if matched_tool is None:
                # 被守卫拦下、未产生 tool_start 且 delta 未带 id 的工具段仍处于 building，
                # 在此按顺序定型为终态（如 failed），避免被后续断流截断越过。
                for segment in segments:
                    if segment.get("type") != "tool":
                        continue
                    tool = segment["tool"]
                    if tool.get("status") != "building":
                        continue
                    if event_name and tool.get("name") and tool.get("name") != event_name:
                        continue
                    matched_tool = tool
                    break
            if matched_tool is not None:
                if run_id:
                    matched_tool["run_id"] = run_id
                    if not matched_tool.get("id"):
                        matched_tool["id"] = run_id
                matched_tool["result"] = result_text
                matched_tool["status"] = normalized_status


def build_conversation_snapshot(session, *, sequencer) -> dict:
    """构造一次权威会话快照，包括空历史和当前生成草稿。"""
    session_id = str(session.session_id)
    active_stream = sequencer.get_active_stream(session_id)
    record = session.record
    if active_stream is not None:
        baseline = active_stream.get("baseline_record_length")
        if isinstance(baseline, int) and baseline >= 0:
            record = record[:baseline]
    from src.agent.session_proposals import effective_proposals
    snapshot: dict = {
        "type": "snapshot",
        "session_id": session_id,
        "messages": [
            message for message in record
            if is_visible_to_frontend(message)
        ],
        "status": str(getattr(session, "status", "running") or "running"),
        "revision": sequencer.get_session_revision(session_id),
        "active_stream": active_stream,
        "pending_input": deepcopy(getattr(session, "pending_input", None)),
        "awaiting_reply": getattr(session, "awaiting_reply", False) is True,
        "task_plan": deepcopy(getattr(session, "task_plan", []) or []),
        "proposals": effective_proposals(session),
    }
    token_usage = getattr(session, "token_usage", None)
    if token_usage:
        snapshot["token_usage"] = token_usage
    last_error = getattr(session, "last_error", None)
    failed_turn = getattr(session, "failed_turn", None)
    if (
        (snapshot["status"] == "error" or isinstance(failed_turn, dict))
        and isinstance(last_error, dict)
    ):
        snapshot["last_error"] = dict(last_error)
    if isinstance(failed_turn, dict):
        snapshot["failed_turn"] = deepcopy(failed_turn)
    snapshot["failed_turns"] = deepcopy(getattr(session, "failed_turns", []) or [])
    snapshot["turn_failures"] = deepcopy(getattr(session, "turn_failures", []) or [])
    retrying_failure_id = getattr(session, "_retrying_failure_id", None)
    snapshot["retrying_failure_id"] = (
        retrying_failure_id
        if active_stream is not None and isinstance(retrying_failure_id, str) and retrying_failure_id
        else None
    )
    if hasattr(session, "input_receipt_info"):
        snapshot["input_receipts"] = session.input_receipt_info()
    if hasattr(session, "follow_up_snapshot"):
        snapshot.update(session.follow_up_snapshot())
    # 每条快照各自取样，供前端计算与服务端的时钟偏移。
    snapshot["server_time"] = _server_utc_timestamp()
    return snapshot
