"""P3 UV：list_sessions、get_session，以及 delete_session 的逐项确认。"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import ToolMessage

from src import config
from src.agent.definition import (
    ALL_AGENT_DISALLOWED_TOOLS,
    AgentDefinition,
    expand_legacy_session_view_names,
    resolve_agent_tools,
)
from src.agent.session import AgentSession
from src.agent.session_catalog import SessionMetadata
from src.agent.session_manager import SessionManager
from src.agent.session_view import (
    delete_sessions_for_caller,
    get_session_view,
    list_sessions_for_caller,
)
from src.core.approval_manager import ApprovalManager
from src.core.core_tool_implementations import is_core_tool_implementation
from src.core.tool_results import normalize_core_tool_result
from src.mcp.tool_adapter import create_session_tools
from src.session.context import set_session_context
from src.session.tool_assembler import SUB_SESSION_DISALLOWED_TOOLS, ToolAssembler
from src.tools.registry import ToolRegistry
from tests._agent_tools_sub_layer_support import _isolate_storage

_HIDDEN = {
    "parent_id", "message_count", "type", "awaiting_approval", "turn_finished",
    "status_label", "origin_session_id", "model_id", "model_params",
    "sessions", "active_count", "total_count",
}
_ROW_KEYS = {
    "session_id", "title", "status", "agent_type", "runtime_kind", "model",
    "reasoning_effort", "updated_at", "last_reply_preview",
}
_REPO_GROUPS = Path(__file__).resolve().parents[1] / "config" / "tool_groups_config.json"


@pytest.fixture
def manager(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    return SessionManager()


def _make(
    session_id: str,
    *,
    session_type: str = "main",
    parent_id: str | None = None,
    origin: str | None = None,
    title: str = "",
    status: str = "completed",
    updated_at: str = "2026-01-01T00:00:00+00:00",
    model_id: str | None = None,
    effort: str | None = None,
    last_error: dict | None = None,
    runtime_scope: str | None = None,
    lifecycle_profile: str = "task",
    workspace_path: str | None = None,
) -> AgentSession:
    session = AgentSession(
        session_id=session_id,
        session_type=session_type,
        parent_id=parent_id,
        task_description=title,
        runtime_scope=runtime_scope,
        lifecycle_profile=lifecycle_profile,
        workspace_path=workspace_path,
    )
    session.custom_title = title or None
    session.origin_session_id = origin
    session.status = status
    session.updated_at = updated_at
    session.model_id = model_id
    if effort is not None:
        session.model_params = {"reasoning_effort": effort}
    session.last_error = last_error
    return session


def _add(manager: SessionManager, session: AgentSession) -> AgentSession:
    manager.register_runtime_session(session)
    return session


def _ids(result: dict) -> list[str]:
    return [item["session_id"] for item in result["sessions"]]


def _assert_row(row: dict, *, detail: bool = False) -> None:
    assert _HIDDEN.isdisjoint(row)
    assert _ROW_KEYS <= set(row)
    if "last_error" in row:
        assert set(row["last_error"]) == {"code", "message"}
    if detail:
        assert {"task", "created_at", "workspace_path", "final_output", "final_output_truncated"} <= set(row)
        assert row["task"] == row["title"][:100]
    else:
        assert "final_output" not in row
        assert "final_output_truncated" not in row


class ScriptedApproval:
    def __init__(self, outcomes: list[str]):
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []
        self.rejected: list[tuple[str, str]] = []
        self.wait_seen_calls: list[int] = []

    def request_approval(self, command, session_id, tool_name="execute_command", workspace=""):
        request_id = f"r{len(self.calls)}"
        self.calls.append({
            "command": command,
            "session_id": session_id,
            "tool_name": tool_name,
            "workspace": workspace,
        })
        return SimpleNamespace(request_id=request_id)

    async def wait_for_approval(self, request_id, timeout=None):
        self.wait_seen_calls.append(len(self.calls))
        return self.outcomes.pop(0)

    def reject(self, request_id, reason=""):
        self.rejected.append((request_id, reason))
        return True


def test_list_scope_relation_limit_and_running_count(manager):
    caller = _add(manager, _make(
        "caller", title="调用方", updated_at="2026-06-01T00:00:00+00:00", workspace_path="/work",
    ))
    parent = _add(manager, _make("parent", title="父会话", updated_at="2026-05-01T00:00:00+00:00"))
    origin = _add(manager, _make("origin", title="发起方", updated_at="2026-04-01T00:00:00+00:00"))
    caller.parent_id = parent.session_id
    caller.origin_session_id = origin.session_id
    manager._session_catalog.upsert_session(caller)
    own_sub = _add(manager, _make(
        "own-sub", session_type="sub", parent_id=caller.session_id, title="直接子代理",
        status="running", updated_at="2026-01-02T00:00:00+00:00", model_id="acme:one", effort="high",
    ))
    _add(manager, _make(
        "own-started", title="我发起的", origin=caller.session_id, status="streaming",
        updated_at="2026-03-01T00:00:00+00:00",
    ))
    _add(manager, _make(
        "grand", session_type="sub", parent_id=own_sub.session_id, title="孙会话",
        status="running", updated_at="2026-07-01T00:00:00+00:00",
    ))
    _add(manager, _make("other-top", title="无关顶层", updated_at="2026-02-01T00:00:00+00:00"))
    _add(manager, _make(
        "other-child", session_type="sub", parent_id="other-top", title="无关下级",
        updated_at="2026-08-01T00:00:00+00:00",
    ))
    own_sub.record.append({"type": "assistant", "content": "子代理回复"})

    mine = list_sessions_for_caller(manager, caller.session_id)
    assert mine["running_count"] == 2
    assert _ids(mine) == ["parent", "origin", "own-started", "own-sub"]
    by_id = {item["session_id"]: item for item in mine["sessions"]}
    assert by_id["own-sub"]["relation"] == "sub"
    assert by_id["own-started"]["relation"] == "originated"
    assert by_id["parent"]["relation"] == "parent"
    assert by_id["origin"]["relation"] == "origin"
    assert by_id["own-sub"]["model"] == "acme:one"
    assert by_id["own-sub"]["reasoning_effort"] == "high"
    assert by_id["own-sub"]["last_reply_preview"] == "子代理回复"
    assert by_id["parent"]["model"] is None
    assert by_id["parent"]["reasoning_effort"] is None
    for row in mine["sessions"]:
        _assert_row(row)

    limited = list_sessions_for_caller(manager, caller.session_id, limit=1)
    assert _ids(limited) == ["parent"]
    assert limited["running_count"] == 2
    assert list_sessions_for_caller(manager, caller.session_id, limit=0)["sessions"] == []

    everyone = list_sessions_for_caller(manager, caller.session_id, scope="all")
    assert _ids(everyone) == ["parent", "origin", "own-started", "other-top", "own-sub"]
    assert everyone["running_count"] == 2
    assert "caller" not in _ids(everyone)
    assert "grand" not in _ids(everyone)
    assert "other-child" not in _ids(everyone)

    assert list_sessions_for_caller(manager, caller.session_id, scope="foreign")["code"] == "invalid_argument"
    assert list_sessions_for_caller(manager, caller.session_id, limit=True)["code"] == "invalid_argument"
    assert list_sessions_for_caller(manager, "", scope="mine")["code"] == "session_required"


def test_scope_all_includes_top_level_caller_without_relation(manager):
    caller = _add(manager, _make("caller", title="自己", updated_at="2026-01-01T00:00:00+00:00"))
    listed = list_sessions_for_caller(manager, caller.session_id, scope="all")
    row = next(item for item in listed["sessions"] if item["session_id"] == "caller")
    assert "relation" not in row
    assert list_sessions_for_caller(manager, caller.session_id)["sessions"] == []


def test_hot_memory_beats_file_and_cold_file_refreshes_without_summary_keys(manager):
    hot = _make(
        "hot", title="热会话", model_id="disk:old", effort="low",
        last_error={"code": "old", "message": "旧错误", "occurred_at": "2026-01-01T00:00:00+00:00"},
    )
    hot.save()
    hot.model_id = "mem:new"
    hot.model_params = {"reasoning_effort": "high", "temperature": 0.2}
    hot.last_error = {
        "code": "new", "message": "新错误", "occurred_at": "2026-01-02T00:00:00+00:00",
        "provider_error_code": "hidden",
    }
    _add(manager, hot)

    cold = _make(
        "cold", title="冷会话", model_id="file:model", effort="medium", updated_at="2026-02-01T00:00:00+00:00",
        last_error={
            "code": "missing_model", "message": "模型不存在",
            "occurred_at": "2026-02-01T00:00:00+00:00", "provider_error_code": "hidden",
        },
    )
    cold.record.append({"type": "assistant", "content": "冷" * 250})
    cold.save()
    manager._session_catalog._entries[cold.session_id] = SessionMetadata(
        session_id=cold.session_id, session_type="main", parent_id=None, status="completed",
        task="过期标题", message_count=0, created_at=cold.created_at, updated_at=cold.updated_at,
        last_message="", agent_type="main", runtime_scope="interactive", persisted_status="completed",
        model_fields_loaded=False,
    )
    incomplete = _add(manager, _make(
        "incomplete", title="错误不完整", updated_at="2026-01-15T00:00:00+00:00",
        last_error={"code": "only-code", "message": "", "occurred_at": "2026-01-15T00:00:00+00:00"},
    ))

    caller = _add(manager, _make("caller", title="调用方"))
    listed = list_sessions_for_caller(manager, caller.session_id, scope="all")
    by_id = {item["session_id"]: item for item in listed["sessions"]}
    assert by_id["hot"]["model"] == "mem:new"
    assert by_id["hot"]["reasoning_effort"] == "high"
    assert by_id["hot"]["last_error"] == {"code": "new", "message": "新错误"}
    assert by_id["cold"]["title"] == "冷会话"
    assert by_id["cold"]["model"] == "file:model"
    assert by_id["cold"]["reasoning_effort"] == "medium"
    assert by_id["cold"]["last_error"] == {"code": "missing_model", "message": "模型不存在"}
    assert by_id["cold"]["last_reply_preview"] == "冷" * 200
    assert "last_error" not in by_id["incomplete"]
    assert cold.session_id not in manager.sessions

    refreshed = manager._session_catalog.get(cold.session_id)
    assert refreshed is not None and refreshed.model == "file:model"
    for summary in (refreshed.to_summary(), hot.get_summary(), incomplete.get_summary()):
        assert {"model", "reasoning_effort", "last_error"}.isdisjoint(summary)
    for summary in manager.get_main_session_summaries():
        assert {"model", "reasoning_effort", "last_error"}.isdisjoint(summary)


def test_list_projects_awaiting_approval_status_only(manager):
    caller = _add(manager, _make("caller"))
    sub = _add(manager, _make("sub", session_type="sub", parent_id=caller.session_id, title="等待审批"))
    manager._approval_manager = SimpleNamespace(pending_approvals={
        "req": SimpleNamespace(session_id=sub.session_id, status="pending"),
    })
    listed = list_sessions_for_caller(manager, caller.session_id)
    row = listed["sessions"][0]
    assert row["status"] == "awaiting_approval"
    assert "awaiting_approval" not in row
    assert "status_label" not in row


def test_get_session_whitelist_self_other_and_wait_guard(manager):
    caller = _add(manager, _make("caller", title="调用方" * 40, workspace_path="/work/caller"))
    caller.record.append({"type": "assistant", "content": "x" * 20_001})
    parent = _add(manager, _make("parent", title="父会话"))
    origin = _add(manager, _make("origin", title="发起方"))
    caller.parent_id = parent.session_id
    caller.origin_session_id = origin.session_id
    manager._session_catalog.upsert_session(caller)
    own = _add(manager, _make(
        "own", session_type="sub", parent_id=caller.session_id, title="自己的", status="idle",
        model_id="acme:own", effort="low",
    ))
    own.record.append({"type": "assistant", "content": "自己的回复"})
    other = _add(manager, _make("other", title="别人的", model_id="acme:other"))
    other.record.append({"type": "assistant", "content": "别人的回复"})
    approval = ScriptedApproval([])
    manager._approval_manager = approval
    calls: list[dict] = []
    original = manager.check_sub_progress

    async def spy(**kwargs):
        calls.append(kwargs)
        return await original(**kwargs)

    manager.check_sub_progress = spy

    async def scenario():
        viewed = await get_session_view(manager, "self", caller_session_id=caller.session_id)
        assert viewed["success"] is True
        assert viewed["session_id"] == caller.session_id
        assert "relation" not in viewed
        assert viewed["task"] == ("调用方" * 40)[:100]
        assert len(viewed["task"]) == 100
        assert viewed["workspace_path"] == "/work/caller"
        assert viewed["final_output"] == "x" * 20_000
        assert viewed["final_output_truncated"] is True
        _assert_row(viewed, detail=True)
        assert calls == []

        foreign = await get_session_view(manager, other.session_id, caller_session_id=caller.session_id)
        assert foreign["relation"] == "other"
        assert foreign["title"] == "别人的"
        assert foreign["final_output"] == "别人的回复"
        assert foreign["final_output_truncated"] is False
        assert foreign["model"] == "acme:other"
        assert approval.calls == []
        assert calls == []

        for target in ("self", parent.session_id, origin.session_id, other.session_id):
            before = manager._session_changes.waiter_count(caller.session_id if target == "self" else target)
            denied = await get_session_view(
                manager, target, caller_session_id=caller.session_id, wait_for="change", timeout_seconds=5,
            )
            assert denied == {
                "success": False,
                "code": "wait_not_allowed",
                "message": "只能等待自己的子代理或自己直接发起的会话",
            }
            assert manager._session_changes.waiter_count(caller.session_id if target == "self" else target) == before
        assert calls == []

        immediate = await get_session_view(manager, own.session_id, caller_session_id=caller.session_id)
        assert immediate["relation"] == "sub"
        assert immediate["final_output"] == "自己的回复"
        assert "wait_outcome" not in immediate
        assert calls == []

        missing = await get_session_view(manager, "missing", caller_session_id=caller.session_id)
        assert missing["code"] == "session_not_found"
        assert await get_session_view(manager, "", caller_session_id=caller.session_id)
        assert (await get_session_view(
            manager, own.session_id, caller_session_id=caller.session_id, wait_for="later",
        ))["code"] == "invalid_argument"

        waiter = asyncio.create_task(get_session_view(
            manager, own.session_id, caller_session_id=caller.session_id,
            wait_for="change", timeout_seconds=2,
        ))
        await asyncio.sleep(0)
        assert manager._session_changes.waiter_count(own.session_id) == 1
        manager._signal_session_update(own.session_id)
        changed = await asyncio.wait_for(waiter, timeout=2)
        assert changed["wait_outcome"] == "changed"
        assert changed["terminal"] is False
        assert "elapsed_seconds" in changed
        assert "attention_required" in changed
        assert "sessions" not in changed
        assert changed["final_output"] == "自己的回复"
        _assert_row(changed, detail=True)
        assert calls[0]["session_id"] == own.session_id
        assert calls[0]["wait_for"] == "change"

        timed = await get_session_view(
            manager, own.session_id, caller_session_id=caller.session_id,
            wait_for="terminal_or_attention", timeout_seconds=0.05,
        )
        assert timed["wait_outcome"] == "timeout"
        assert timed["success"] is True

    asyncio.run(scenario())


def test_legacy_names_map_to_view_tools_without_rewriting_groups(tmp_path, manager):
    assert expand_legacy_session_view_names(None) is None
    assert expand_legacy_session_view_names(["*"]) == ["*"]
    original = ["check_sub_progress", "read_file", "check_main_progress"]
    assert expand_legacy_session_view_names(original) == ["list_sessions", "get_session", "read_file"]
    assert original == ["check_sub_progress", "read_file", "check_main_progress"]

    available = [SimpleNamespace(name=name) for name in (
        "list_sessions", "get_session", "read_file", "delete_session", "start_session",
    )]
    whitelist = ["check_sub_progress", "read_file"]
    allowed = AgentDefinition(agent_type="observer", description="", tools=whitelist)
    resolved = {tool.name for tool in resolve_agent_tools(allowed, available, [])}
    assert resolved == {"list_sessions", "get_session", "read_file"}
    assert allowed.tools == ["check_sub_progress", "read_file"]

    blocked = AgentDefinition(
        agent_type="observer", description="", tools=["*"], disallowed_tools=["check_main_progress"],
    )
    denied = {tool.name for tool in resolve_agent_tools(blocked, available, [SimpleNamespace(name="send_message")])}
    assert {"list_sessions", "get_session"}.isdisjoint(denied)
    assert "read_file" in denied and "send_message" in denied
    assert blocked.disallowed_tools == ["check_main_progress"]
    assert {"list_sessions", "get_session"}.isdisjoint(ALL_AGENT_DISALLOWED_TOOLS)
    assert {"list_sessions", "get_session"} <= SUB_SESSION_DISALLOWED_TOOLS

    class StubRegistry:
        def instantiate_all(self, **_deps):
            return list(create_session_tools(manager))

    assembler = ToolAssembler(manager, StubRegistry())
    # 本测试没有初始化智能体配置，按类型查会落到 subagent。这里只验证 main 模板分支。
    assembler._resolve_prompt_template = lambda _agent_type: "main"
    stripped = {
        tool.name for tool in assembler.build(
            "main", session_type="main",
            agent_definition=AgentDefinition(
                agent_type="main", description="m", prompt_template="main", tools=["*"],
                disallowed_tools=["check_sub_progress"],
            ),
        )
    }
    assert {"list_sessions", "get_session"}.isdisjoint(stripped)
    assert "delete_session" in stripped

    legacy_path = tmp_path / "groups.json"
    legacy_text = json.dumps({
        "groups": [{
            "id": "session_main", "name": "会话", "description": "",
            "tool_ids": ["check_sub_progress", "check_main_progress", "read_file"],
        }],
    }, ensure_ascii=False)
    legacy_path.write_text(legacy_text, encoding="utf-8")
    registry = ToolRegistry(str(legacy_path))
    assert registry.get_tool_group_id("list_sessions") == "session_main"
    assert registry.get_tool_group_id("get_session") == "session_main"
    assert registry.get_tool_group_id("check_sub_progress") == "__ungrouped__"
    assert registry._groups[0]["tool_ids"] == ["list_sessions", "get_session", "read_file"]
    assert legacy_path.read_text(encoding="utf-8") == legacy_text

    repo = ToolRegistry(str(_REPO_GROUPS))
    assert repo.get_tool_group_id("list_sessions") == "session_main"
    assert repo.get_tool_group_id("get_session") == "session_main"
    assert repo.get_tool_group_id("check_sub_progress") == "__ungrouped__"
    assert repo.get_tool_group_id("update_plan") == "session_main"


def test_view_tools_replace_old_names_and_keep_execution_guard(manager):
    names = {tool.name for tool in create_session_tools(manager)}
    assert {"list_sessions", "get_session"} <= names
    assert {"check_sub_progress", "check_main_progress"}.isdisjoint(names)
    listed = next(tool for tool in create_session_tools(manager) if tool.name == "list_sessions")
    single = next(tool for tool in create_session_tools(manager) if tool.name == "get_session")
    assert listed.args_schema.model_fields["scope"].default == "mine"
    assert listed.args_schema.model_fields["limit"].default == 20
    assert single.args_schema.model_fields["wait_for"].default == "none"
    assert single.args_schema.model_fields["timeout_seconds"].default == 0
    assert is_core_tool_implementation(listed)
    assert is_core_tool_implementation(single)
    failed = normalize_core_tool_result(
        listed,
        ToolMessage(content='{"success": false, "code": "x"}', tool_call_id="c1", name="list_sessions"),
    )
    assert failed.status == "error"

    caller = _add(manager, _make("caller", title="调用方"))
    sub = _add(manager, _make("sub", session_type="sub", parent_id=caller.session_id))

    async def scenario():
        try:
            set_session_context()
            missing = json.loads(await listed.ainvoke({}))
            assert missing["code"] == "session_required"

            set_session_context(session=sub, session_id=sub.session_id, session_type="sub")
            for tool, args in ((listed, {}), (single, {"session_id": "caller"})):
                denied = json.loads(await tool.ainvoke(args))
                assert denied["success"] is False
                assert denied["code"] == "sub_session_forbidden"
                assert tool.name in denied["message"]

            set_session_context(session=caller, session_id=caller.session_id, session_type="main")
            body = json.loads(await listed.ainvoke({"scope": "mine", "limit": 20}))
            assert body["success"] is True
            assert _ids(body) == [sub.session_id]
        finally:
            set_session_context()

    asyncio.run(scenario())


def test_delete_own_sessions_skip_approval_and_remove_descendants(manager):
    caller = _add(manager, _make("caller", title="调用方", workspace_path="/work/caller"))
    child = _add(manager, _make("child", session_type="sub", parent_id=caller.session_id, title="子代理"))
    grand = _add(manager, _make("grand", session_type="sub", parent_id=child.session_id, title="孙会话"))
    started = _add(manager, _make("started", title="我发起的", origin=caller.session_id))
    started_child = _add(manager, _make(
        "started-child", session_type="sub", parent_id=started.session_id, title="发起的下级",
    ))
    for session in (caller, child, grand, started, started_child):
        session.save()
    approval = ScriptedApproval([])
    manager._approval_manager = approval

    async def scenario():
        result = await delete_sessions_for_caller(
            manager, [child.session_id, started.session_id], caller.session_id,
        )
        assert result["success"] is True
        assert result["success_count"] == 2
        assert approval.calls == []
        assert manager.get_session(caller.session_id) is caller
        for session_id in ("child", "grand", "started", "started-child"):
            assert manager.get_session(session_id) is None

    asyncio.run(scenario())


def test_delete_other_sessions_confirms_in_order_and_keeps_own_work(manager, monkeypatch):
    caller = _add(manager, _make("caller", title="调用方", workspace_path="/work/caller"))
    parent = _add(manager, _make("parent", title="父会话"))
    origin = _add(manager, _make("origin", title="发起方"))
    caller.parent_id = parent.session_id
    caller.origin_session_id = origin.session_id
    manager._session_catalog.upsert_session(caller)
    own = _add(manager, _make("own", session_type="sub", parent_id=caller.session_id, title="仍要删除"))
    blank = _add(manager, _make("blank", title=""))
    solo = _add(manager, _make("solo", title="单独"))
    first = _add(manager, _make("first", title="第一"))
    second = _add(manager, _make("second", title="第二"))
    other = _add(manager, _make("other", title="旁路"))
    _add(manager, _make("other-a", session_type="sub", parent_id=other.session_id, title="甲"))
    _add(manager, _make("other-b", session_type="sub", parent_id=other.session_id, title="乙"))
    for session in manager.sessions.values():
        session.save()

    async def scenario():
        approval = ScriptedApproval(["rejected"])
        manager._approval_manager = approval
        rejected = await delete_sessions_for_caller(
            manager, [solo.session_id, own.session_id], caller.session_id,
        )
        assert rejected["success"] is False
        assert rejected["details"][0]["code"] == "approval_rejected"
        assert rejected["details"][1]["success"] is True
        assert approval.calls == [{
            "command": "「单独」",
            "session_id": caller.session_id,
            "tool_name": "delete_session",
            "workspace": "/work/caller",
        }]
        assert manager.get_session(solo.session_id) is not None
        assert manager.get_session(own.session_id) is None

        ordered = ScriptedApproval(["rejected", "approved"])
        manager._approval_manager = ordered
        batch = await delete_sessions_for_caller(
            manager, [first.session_id, second.session_id], caller.session_id,
        )
        assert ordered.wait_seen_calls == [1, 2]
        assert [item["command"] for item in ordered.calls] == ["「第一」", "「第二」"]
        assert batch["details"][0]["code"] == "approval_rejected"
        assert batch["details"][1]["success"] is True
        assert manager.get_session(first.session_id) is not None
        assert manager.get_session(second.session_id) is None

        family = ScriptedApproval(["approved", "rejected", "timeout", "nope"])
        manager._approval_manager = family
        confirmed = await delete_sessions_for_caller(manager, [
            other.session_id, parent.session_id, origin.session_id, blank.session_id, "missing",
        ], caller.session_id)
        assert family.calls[0]["command"] == "「旁路」和它的 2 个子会话"
        assert family.calls[1]["command"] == "「父会话」和它的 1 个子会话"
        assert family.calls[2]["command"] == "「发起方」"
        assert family.calls[3]["command"] == "「」"
        assert confirmed["details"][0]["success"] is True
        assert confirmed["details"][1]["code"] == "approval_rejected"
        assert confirmed["details"][2]["code"] == "approval_timeout"
        assert confirmed["details"][3]["code"] == "approval_rejected"
        assert "未找到会话 missing" in confirmed["details"][4]["message"]
        assert "code" not in confirmed["details"][4]
        for session_id in ("other", "other-a", "other-b"):
            assert manager.get_session(session_id) is None
        assert manager.get_session(parent.session_id) is not None
        assert manager.get_session(origin.session_id) is not None
        assert manager.get_session(blank.session_id) is not None
        assert len(family.calls) == 4

        manager._approval_manager = None
        unavailable = await delete_sessions_for_caller(manager, [blank.session_id], caller.session_id)
        assert unavailable["details"][0]["code"] == "approval_unavailable"
        assert manager.get_session(blank.session_id) is not None

        monkeypatch.setattr(config, "CODING_CMD_MODE", "allow_all")
        monkeypatch.setattr(config, "CODING_APPROVAL_TIMEOUT", 30)
        live = ApprovalManager()
        manager._approval_manager = live
        pending_task = asyncio.create_task(delete_sessions_for_caller(
            manager, [blank.session_id], caller.session_id,
        ))
        await asyncio.sleep(0)
        pending = live.get_pending()
        assert len(pending) == 1
        assert pending[0]["tool_name"] == "delete_session"
        assert pending[0]["command"] == "「」"
        assert live.approve(pending[0]["request_id"]) is True
        allowed = await pending_task
        assert allowed["success"] is True
        assert manager.get_session(blank.session_id) is None

    asyncio.run(scenario())


def test_delete_unattended_callers_remove_own_sessions_without_asking(manager):
    async def scenario():
        for marker, kwargs in (
            ("cron", {}),
            ("workflow", {"runtime_scope": "workflow"}),
            ("plugin", {"lifecycle_profile": "detached_conversation"}),
        ):
            caller = _add(manager, _make(marker, title=marker, **kwargs))
            if marker == "cron":
                caller._checkpoint_kind = "cron"
            own = _add(manager, _make(f"{marker}-own", session_type="sub", parent_id=caller.session_id))
            for session in (caller, own):
                session.save()
            approval = ScriptedApproval(["approved"])
            manager._approval_manager = approval
            result = await delete_sessions_for_caller(
                manager, [own.session_id, "someone-else"], caller.session_id,
            )
            assert result["success"] is False
            assert "code" not in result
            assert result["success_count"] == 1
            assert result["fail_count"] == 1
            assert result["details"][0]["success"] is True
            assert result["details"][0]["session_id"] == own.session_id
            assert "code" not in result["details"][1]
            assert "未找到会话 someone-else" in result["details"][1]["message"]
            assert approval.calls == []
            assert manager.get_session(own.session_id) is None
            assert manager.get_session(caller.session_id) is caller

            removed = await delete_sessions_for_caller(
                manager, [caller.session_id], caller.session_id,
            )
            assert removed["success"] is True
            assert removed["success_count"] == 1
            assert approval.calls == []
            assert manager.get_session(caller.session_id) is None
        empty = await delete_sessions_for_caller(manager, [], "missing-caller")
        assert empty["success"] is True
        assert empty["success_count"] == 0
        assert empty["fail_count"] == 0
        assert empty["details"] == []
        assert "code" not in empty

    asyncio.run(scenario())


def test_delete_unattended_caller_removes_own_sub_and_denies_foreign_session(manager):
    caller = _add(manager, _make("cron-caller", title="定时任务"))
    caller._checkpoint_kind = "cron"
    own = _add(manager, _make(
        "own-sub", session_type="sub", parent_id=caller.session_id, title="自己的子代理",
    ))
    foreign = _add(manager, _make("foreign", title="别人的会话"))
    for session in (caller, own, foreign):
        session.save()
    approval = ScriptedApproval(["approved"])
    manager._approval_manager = approval

    async def scenario():
        result = await delete_sessions_for_caller(
            manager, [own.session_id, foreign.session_id], caller.session_id,
        )
        assert result["success"] is False
        assert "code" not in result
        assert result["success_count"] == 1
        assert result["fail_count"] == 1
        assert result["details"][0]["session_id"] == own.session_id
        assert result["details"][0]["success"] is True
        assert result["details"][1]["session_id"] == foreign.session_id
        assert result["details"][1]["success"] is False
        assert result["details"][1]["code"] == "permission_denied"
        assert approval.calls == []
        assert manager.get_session(own.session_id) is None
        assert manager.get_session(foreign.session_id) is foreign

    asyncio.run(scenario())


def test_delete_confirmation_cancel_rejects_the_request_and_keeps_the_session(manager):
    caller = _add(manager, _make("caller", title="调用方"))
    target = _add(manager, _make("target", title="目标"))
    approval = ScriptedApproval([])

    async def cancel_wait(request_id, timeout=None):
        raise asyncio.CancelledError()

    approval.wait_for_approval = cancel_wait
    manager._approval_manager = approval

    async def scenario():
        with pytest.raises(asyncio.CancelledError):
            await delete_sessions_for_caller(manager, [target.session_id], caller.session_id)
        assert approval.rejected == [("r0", "cancelled")]
        assert manager.get_session(target.session_id) is target

    asyncio.run(scenario())


def test_delete_self_uses_existing_main_tree_without_approval(manager):
    caller = _add(manager, _make("caller", title="调用方"))
    child = _add(manager, _make("child", session_type="sub", parent_id=caller.session_id, title="下级"))
    for session in (caller, child):
        session.save()
    approval = ScriptedApproval(["approved"])
    manager._approval_manager = approval

    async def scenario():
        result = await delete_sessions_for_caller(manager, [caller.session_id], caller.session_id)
        assert result["success"] is True
        assert approval.calls == []
        assert manager.get_session(caller.session_id) is None
        assert manager.get_session(child.session_id) is None

    asyncio.run(scenario())
