"""Validate the entry binding of independent history sessions."""
from __future__ import annotations

from copy import deepcopy
import re

from src.agent.checkpoint_branches import branch_error

# 旧数据里产品助手会话的标记。社区版不支持这类会话，只识别它来隐藏并拒绝打开。
UNSUPPORTED_SESSION_PROFILE = "detached_conversation"

CONTROL_TOOLS = frozenset({
    "complete_task", "complete_node_task", "reject_upstream", "auto_complete_node_task",
    "set_workflow_variable", "start_workflow_task", "approve_node", "create_and_attach_task",
    "stop_task", "retry_node", "skip_node",
})


def validate_origin(session):
    reference = getattr(session, "session_checkpoint", None) or {}
    origin = reference.get("origin")
    if origin is None:
        generated_identity = re.fullmatch(r"history:[0-9a-f]{32}", getattr(session, "external_ref", "") or "")
        if (generated_identity or reference.get("independent_history")
                or any(entry.get("inherited_from_session_id") for entry in getattr(session, "record", []))):
            raise branch_error("独立历史会话来源引用缺损")
        return None
    required = ("source_session_id", "source_message_id", "root_session_id", "origin_kind", "access_entry",
                "source_resource_owner", "scope_hash", "source_http_execution_policy")
    if (not isinstance(origin, dict) or any(not isinstance(origin.get(key), str) for key in required)
            or not origin["source_session_id"] or not origin["source_message_id"] or not origin["root_session_id"]
            or origin["origin_kind"] not in {"standalone", "workflow", "cron"}
            or origin["access_entry"] != "core"
            or origin["source_http_execution_policy"] not in {"public", "internal_only"}
            or type(origin.get("inherited_record_count")) is not int or origin["inherited_record_count"] < 0
            or origin.get("affects_origin_task") is not False
            or not isinstance(origin.get("tool_allowlist"), list)
            or any(not isinstance(name, str) for name in origin["tool_allowlist"])
            or (origin["origin_kind"] in {"workflow", "cron"} and
                (not isinstance(origin.get("task_id" if origin["origin_kind"] == "workflow" else "cron_job_id"), str)
                 or not origin.get("task_id" if origin["origin_kind"] == "workflow" else "cron_job_id")))):
        raise branch_error("独立历史会话来源或权限引用缺损")
    if (origin["source_http_execution_policy"] != "public" or session.resource_owner
            or origin["source_resource_owner"] or session.scope_hash != origin["scope_hash"]):
        raise branch_error("独立历史会话入口绑定缺损")
    if (session.runtime_scope != "interactive" or session.workflow_id or session.task_id or session.node_id
            or getattr(session, "parent_id", None)):
        raise branch_error("独立历史会话不能持有所属 Task 执行身份")
    if "source_position" in origin and origin["source_position"] != "tail":
        raise branch_error("独立历史会话的来源位置缺损")
    from src.agent.session_checkpoint import checkpoint_kind
    if checkpoint_kind(session) != "standalone" or reference.get("kind") != "standalone":
        raise branch_error("独立历史会话运行类型与入口不匹配")
    count = origin["inherited_record_count"]
    if (count > len(session.record) or any(entry.get("inherited_from_session_id") != origin["source_session_id"] for entry in session.record[:count])
            or any(entry.get("inherited_from_session_id") for entry in session.record[count:])):
        raise branch_error("独立历史会话的继承消息身份缺损")
    return origin


def assert_branch_entry(session):
    if getattr(session, "lifecycle_profile", "") == UNSUPPORTED_SESSION_PROFILE:
        raise branch_error("社区版不支持产品助手会话，不能打开或继续；原数据保持不变",
                           code="session_not_supported", status_code=410)
    origin = validate_origin(session)
    from src.agent.checkpoint_branches import validate_branches
    validate_branches(session)
    if (getattr(session, "session_checkpoint", None) or {}).get("creation_state", "ready") != "ready":
        raise branch_error("历史分支创建未完成，不能执行或切换", code="checkpoint_branch_create_failed", status_code=503)
    return origin


def generic_branch_visible(session):
    if getattr(session, "lifecycle_profile", "") == UNSUPPORTED_SESSION_PROFILE:
        return False
    try:
        validate_origin(session)
        return (getattr(session, "session_checkpoint", None) or {}).get("creation_state", "ready") == "ready"
    except (RuntimeError, AttributeError, TypeError, KeyError):
        return False


def origin_summary(session):
    origin = validate_origin(session)
    if origin is None:
        return {}
    result = {key: deepcopy(origin[key]) for key in ("source_session_id", "source_message_id", "root_session_id",
            "origin_kind", "affects_origin_task")}
    if "source_position" in origin:
        result["source_position"] = origin["source_position"]
    if origin["origin_kind"] in {"workflow", "cron"}:
        source_key = "task_id" if origin["origin_kind"] == "workflow" else "cron_job_id"
        result[f"source_{source_key}"] = origin[source_key]
    return {**result, "independent_history": True, "origin_label": "由历史分叉的独立会话"}


def constrain_branch_tools(session, tools):
    origin = validate_origin(session)
    if origin is None:
        return tools
    allowed = set(origin["tool_allowlist"]) - CONTROL_TOOLS
    return [tool for tool in tools if tool.name in allowed]
