"""第二期单元 U6：own_initiative 建议、dismiss_proposal、update_plan、wrap_up、组装、提示段与回退清理。"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

import src.config as config
from src.agent.definition import AgentDefinition
from src.agent.session import AgentSession
from src.agent.session_history import ForkHistory, _REWIND_STATE
from src.agent.session_manager import SessionManager
from src.agent.session_proposals import effective_proposals
from src.core.token_count import count_text
from src.core.tool_envelope import failure_identity
from src.mcp.tool_adapter import create_session_tools
from src.prompts.manager import PromptManager
from src.prompts.orchestrator import PromptOrchestrator
from src.session.context import _session_ctx, set_session_context
from src.session.tool_assembler import SUB_SESSION_DISALLOWED_TOOLS, ToolAssembler
from src.session_runtime.host import SessionHost
from src.tools.registry import ToolRegistry
from src.web.api_routes import router as api_router
from src.web.event_bus import event_bus
from src.web.ws_handlers import _build_session_snapshot

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_GROUPS_CONFIG = REPO_ROOT / "config" / "tool_groups_config.json"
PROMPTS_CONFIG = REPO_ROOT / "config" / "prompts_config.json"


@pytest.fixture(autouse=True)
def _restore_session_context():
    # `_bind` outside asyncio.run would otherwise leak its session into later test files.
    token = _session_ctx.set({})
    yield
    _session_ctx.reset(token)


def _make_main(session_id: str = "main-u6", *, title: str = "主会话", runtime_kind: str = "native") -> AgentSession:
    s = AgentSession(
        session_id=session_id,
        session_type="main",
        runtime_scope="interactive",
        agent_type="main",
        task_description=title,
    )
    s.runtime_kind = runtime_kind
    return s


def _bind(session: AgentSession) -> None:
    set_session_context(
        session=session,
        session_id=session.session_id,
        session_type=session.session_type,
        runtime_scope=session.runtime_scope,
        workspace_path=session.workspace_path or "",
        parent_id=session.parent_id,
        agent_type=session.agent_type,
        workflow_id=session.workflow_id or "",
        task_id=session.task_id or "",
        lifecycle_profile=session.lifecycle_profile,
        resource_owner=session.resource_owner,
        external_ref=session.external_ref,
        scope_hash=session.scope_hash,
        model_id=session.model_id,
    )


def _capture_events(monkeypatch) -> list[tuple[str, dict]]:
    recorded: list[tuple[str, dict]] = []

    async def fake_event(event: dict):
        recorded.append(("events", dict(event)))

    async def fake_chat(event: dict):
        recorded.append(("chat", dict(event)))

    monkeypatch.setattr(event_bus, "emit_event", fake_event)
    monkeypatch.setattr(event_bus, "emit_chat", fake_chat)
    return recorded


def _stub_validation_ok(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.agent.definition.get_agent_definition",
        lambda agent_type: AgentDefinition(
            agent_type=agent_type, description="stub", prompt_template="main", model="p:m",
        ) if agent_type == "main" else None,
    )
    monkeypatch.setattr(
        "src.agent.definition.unknown_agent_type_error",
        lambda agent_type, sub_session=False: None if agent_type == "main" else f"未知智能体: {agent_type}",
    )
    monkeypatch.setattr(
        "src.session_runtime.availability.validate_runtime_model_selection",
        lambda model, effort, fallback_model_id=None, registry=None: (None, {}),
    )


# ============================================================
# 1. own_initiative 限额、同名拒绝、校验、dismiss_proposal
# ============================================================


def test_own_initiative_turn_limit_duplicate_validation_and_dismiss(monkeypatch, tmp_path):
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    _stub_validation_ok(monkeypatch)
    events = _capture_events(monkeypatch)

    async def scenario():
        mgr = SessionManager()
        session = _make_main("m-prop")
        mgr.register_main(session)
        _bind(session)

        tools = {t.name: t for t in create_session_tools(mgr)}
        start_tool = tools["start_session"]
        dismiss_tool = tools["dismiss_proposal"]

        # 校验不过时不建建议（如无效 agent_type、非 git 目录 worktree）
        bad_agent = await start_tool.ainvoke({
            "initiation": "own_initiative", "title": "坏智能体", "prompt": "内容", "agent_type": "no_such_agent",
        })
        assert failure_identity(bad_agent) == ("invalid_argument", "unknown_agent_type")
        assert session.proposals == []

        bad_wt = await start_tool.ainvoke({
            "initiation": "own_initiative", "title": "坏工作树", "prompt": "内容", "workspace": "worktree",
        })
        assert failure_identity(bad_wt) == ("failed_precondition", "worktree_unavailable")
        assert session.proposals == []

        # 创建 3 条建议，核对 summary 空白压缩与前 200 字截断、不创建新会话
        long_prompt = "  第一行\n\n   第二行\t" + ("字" * 250)
        res1 = json.loads(await start_tool.ainvoke({
            "initiation": "own_initiative", "title": "任务一", "prompt": long_prompt,
        }))
        assert res1["status"] == "open" and res1["proposal_id"]
        assert len(mgr.sessions) == 1
        assert len(session.proposals[0]["summary"]) == 200
        assert session.proposals[0]["summary"].startswith("第一行 第二行 ")
        assert any(ch == "events" and e["type"] == "proposal_updated" for ch, e in events)

        # 同名 open 建议被拒
        dup = await start_tool.ainvoke({
            "initiation": "own_initiative", "title": "任务一", "prompt": "另一段简报",
        })
        assert failure_identity(dup) == ("already_exists", "duplicate_open_proposal")

        res2 = json.loads(await start_tool.ainvoke({
            "initiation": "own_initiative", "title": "任务二", "prompt": "简报二",
        }))
        res3 = json.loads(await start_tool.ainvoke({
            "initiation": "own_initiative", "title": "任务三", "prompt": "简报三",
        }))
        assert res2["status"] == "open" and res3["status"] == "open"

        # 同一轮第 4 条被拒
        fourth = await start_tool.ainvoke({
            "initiation": "own_initiative", "title": "任务四", "prompt": "简报四",
        })
        assert failure_identity(fourth) == ("resource_exhausted", "proposal_turn_limit_exceeded")

        # dismiss_proposal 撤回 open 建议并记 reason；再次撤回拒绝
        dismissed = json.loads(await dismiss_tool.ainvoke({
            "proposal_id": res2["proposal_id"], "reason": "本会话已顺手完成",
        }))
        assert dismissed == {
            "ok": True, "proposal_id": res2["proposal_id"],
            "status": "withdrawn", "reason": "本会话已顺手完成",
        }
        second_dismiss = await dismiss_tool.ainvoke({"proposal_id": res2["proposal_id"]})
        assert failure_identity(second_dismiss) == ("failed_precondition", "proposal_closed")

        # 新一轮开始（原生 _locked_invocation_scope 清零计数）后可以再提（包括已撤回的同名）
        async with session._locked_invocation_scope():
            assert session._turn_proposal_count == 0
            res_next = json.loads(await start_tool.ainvoke({
                "initiation": "own_initiative", "title": "任务二", "prompt": "重提任务二",
            }))
            assert res_next["status"] == "open"

    asyncio.run(scenario())


# ============================================================
# 2. 开始建议两条路（含冷会话激活）、归档、过期、撤回、忽略与接口错误码
# ============================================================


def test_proposal_start_both_paths_cold_session_archive_and_api_errors(monkeypatch, tmp_path):
    sessions_dir = tmp_path / "sessions"
    archive_dir = tmp_path / "archive"
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr("src.agent.session_lifecycle.SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(config, "SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(config, "SESSION_INDEX_ENABLED", False)
    _stub_validation_ok(monkeypatch)
    _capture_events(monkeypatch)

    mgr = SessionManager()
    origin = _make_main("m-origin", title="发起方")
    origin.model_id = "p:m"
    origin.compiled_graph = object()
    mgr.register_main(origin)

    started_calls: list[dict] = []

    async def fake_create_main_session(**kwargs):
        sid = kwargs["session_id"]
        child = _make_main(sid, title=kwargs["title"])
        child.origin_session_id = kwargs["origin_session_id"]
        child.origin_depth = kwargs["origin_depth"]
        child.compiled_graph = object()
        mgr.register_main(child)
        started_calls.append(dict(kwargs))
        return {"success": True, "session_id": sid}

    routed_calls: list[tuple[str, str, str]] = []

    async def fake_route_message(from_session_id: str, to_session_id: str, content: str):
        routed_calls.append((from_session_id, to_session_id, content))
        return {"success": True}

    mgr.create_main_session = fake_create_main_session
    mgr.route_message = fake_route_message

    now = datetime.now(timezone.utc)
    origin.proposals = [
        {
            "proposal_id": "p-api", "title": "接口启动任务", "summary": "接口简报", "prompt": "接口简报",
            "agent_type": None, "model": None, "reasoning_effort": None,
            "workspace": "shared", "branch_hint": None,
            "created_at": now.isoformat(), "expires_at": (now + timedelta(hours=1)).isoformat(),
            "status": "open",
        },
        {
            "proposal_id": "p-tool", "title": "工具启动任务", "summary": "工具简报", "prompt": "工具简报",
            "agent_type": None, "model": None, "reasoning_effort": None,
            "workspace": "shared", "branch_hint": None,
            "created_at": now.isoformat(), "expires_at": (now + timedelta(hours=1)).isoformat(),
            "status": "open",
        },
        {
            "proposal_id": "p-expired", "title": "已过期任务", "summary": "旧简报", "prompt": "旧简报",
            "agent_type": None, "model": None, "reasoning_effort": None,
            "workspace": "shared", "branch_hint": None,
            "created_at": (now - timedelta(days=10)).isoformat(),
            "expires_at": (now - timedelta(seconds=5)).isoformat(),
            "status": "open",
        },
        {
            "proposal_id": "p-ignore", "title": "要忽略任务", "summary": "忽略简报", "prompt": "忽略简报",
            "agent_type": None, "model": None, "reasoning_effort": None,
            "workspace": "shared", "branch_hint": None,
            "created_at": now.isoformat(), "expires_at": (now + timedelta(hours=1)).isoformat(),
            "status": "open",
        },
    ]
    origin.save()

    # 模拟冷会话：从内存卸载 origin，测试开始建议前先自动激活
    mgr.sessions.pop("m-origin", None)
    activated_ids: list[str] = []

    async def fake_activate(session_id: str) -> bool:
        activated_ids.append(session_id)
        loaded = AgentSession.load(session_id)
        assert loaded is not None
        loaded.compiled_graph = object()
        mgr.register_runtime_session(loaded)
        return True

    mgr.activate_main_session = fake_activate

    app = FastAPI()
    app.include_router(api_router)
    app.state.session_manager = mgr
    app.state.storage_retention = SimpleNamespace(_archive_dir=archive_dir)

    with TestClient(app) as client:
        # 详情接口读取时自动把 p-expired 算成 expired
        detail = client.get("/api/sessions/m-origin").json()
        by_id = {p["proposal_id"]: p for p in detail["proposals"]}
        assert by_id["p-expired"]["status"] == "expired"
        assert by_id["p-api"]["status"] == "open"

        # 404 proposal_not_found
        r404 = client.post("/api/sessions/m-origin/proposals/no-such/start")
        assert r404.status_code == 404 and r404.json()["detail"]["code"] == "proposal_not_found"

        # 过期建议不能开始 -> 409 proposal_closed
        r_exp = client.post("/api/sessions/m-origin/proposals/p-expired/start")
        assert r_exp.status_code == 409 and r_exp.json()["detail"]["code"] == "proposal_closed"

        # 忽略接口 -> 200，再开始 -> 409 proposal_closed
        r_ign = client.post("/api/sessions/m-origin/proposals/p-ignore/ignore")
        assert r_ign.status_code == 200 and r_ign.json() == {"ok": True}
        assert client.post("/api/sessions/m-origin/proposals/p-ignore/ignore").status_code == 409
        r_ign_start = client.post("/api/sessions/m-origin/proposals/p-ignore/start")
        assert r_ign_start.status_code == 409 and r_ign_start.json()["detail"]["code"] == "proposal_closed"

        # 路径 1：冷会话通过 REST 接口开始建议 -> 自动激活、开出会话并投递首轮消息
        r_start = client.post("/api/sessions/m-origin/proposals/p-api/start")
        assert r_start.status_code == 200
        new_sid = r_start.json()["session_id"]
        assert new_sid and "m-origin" in activated_ids
        assert started_calls[-1]["origin_session_id"] == "m-origin"
        assert started_calls[-1]["origin_depth"] == 1
        assert routed_calls[-1] == ("m-origin", new_sid, "接口简报")

        # 已开始的建议不能再开始 -> 409
        r_again = client.post("/api/sessions/m-origin/proposals/p-api/start")
        assert r_again.status_code == 409 and r_again.json()["detail"]["code"] == "proposal_closed"

        # 并发上限触发 -> 422 且建议保持 open
        monkeypatch.setattr(config, "START_SESSION_MAX_CONCURRENT_CHILDREN", 0)
        r_422 = client.post("/api/sessions/m-origin/proposals/p-tool/start")
        assert r_422.status_code == 422
        assert r_422.json()["detail"]["code"] == "origin_concurrency_exceeded"
        assert next(p for p in mgr.sessions["m-origin"].proposals if p["proposal_id"] == "p-tool")["status"] == "open"
        monkeypatch.setattr(config, "START_SESSION_MAX_CONCURRENT_CHILDREN", 3)

        # 路径 2：agent 用 start_session(proposal_id=...) 开始建议（其余参数忽略）
        live_origin = mgr.sessions["m-origin"]
        _bind(live_origin)
        start_tool = next(t for t in create_session_tools(mgr) if t.name == "start_session")
        tool_started = json.loads(asyncio.run(start_tool.ainvoke({"proposal_id": "p-tool"})))
        assert tool_started["ok"] is True and tool_started["session_id"]
        assert routed_calls[-1] == ("m-origin", tool_started["session_id"], "工具简报")

        # 已归档会话不能开始建议 -> 422 session_archived
        mgr._storage_hold.add("m-archived")
        r_arch = client.post("/api/sessions/m-archived/proposals/any/start")
        assert r_arch.status_code == 422 and r_arch.json()["detail"]["code"] == "session_archived"
        mgr._storage_hold.discard("m-archived")


# ============================================================
# 3. update_plan 持久化、session_id 校验与快照/摘要边界
# ============================================================


def test_update_plan_persistence_session_ownership_and_summary_exclusion(monkeypatch, tmp_path):
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr("src.agent.session_lifecycle.SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(config, "SESSIONS_DIR", sessions_dir)
    events = _capture_events(monkeypatch)

    async def scenario():
        mgr = SessionManager()
        main = _make_main("m-plan")
        own_sub = AgentSession(session_id="sub-own", session_type="sub", parent_id="m-plan", runtime_scope="interactive")
        own_child = _make_main("child-own")
        own_child.origin_session_id = "m-plan"
        other_main = _make_main("m-other")
        for s in (main, own_sub, own_child, other_main):
            mgr.register_runtime_session(s)

        _bind(main)
        update_plan = next(t for t in create_session_tools(mgr) if t.name == "update_plan")

        # 超过 12 项被拒
        too_many = [{"content": f"步骤 {i}", "status": "pending"} for i in range(13)]
        assert failure_identity(await update_plan.ainvoke({"items": too_many})) == (
            "invalid_argument", "too_many_plan_items",
        )

        # 关联非本会话的子代理/发起会话被拒
        bad_sid = await update_plan.ainvoke({
            "items": [{"content": "偷看别人", "status": "in_progress", "session_id": "m-other"}],
        })
        assert failure_identity(bad_sid) == ("permission_denied", "invalid_plan_session_id")

        # 关联自己的子代理与自己直接发起的会话通过并持久化
        ok = json.loads(await update_plan.ainvoke({
            "items": [
                {"content": "调研代码", "status": "completed", "session_id": "sub-own"},
                {"content": "并行实现", "status": "in_progress", "session_id": "child-own"},
                {"content": "验收收尾", "status": "pending"},
            ],
        }))
        assert ok["ok"] is True and len(ok["task_plan"]) == 3
        assert any(ch == "events" and e["type"] == "task_plan_updated" for ch, e in events)

        # 列表摘要不带 task_plan / proposals；/ws/chat 快照带
        summary = main.get_summary()
        assert "task_plan" not in summary and "proposals" not in summary
        snap = _build_session_snapshot(main)
        assert len(snap["task_plan"]) == 3 and snap["proposals"] == []

        # 重启加载后仍在
        reloaded = AgentSession.load("m-plan")
        assert reloaded is not None and len(reloaded.task_plan) == 3
        assert reloaded.task_plan[0]["session_id"] == "sub-own"

        # 传空列表清空
        cleared = json.loads(await update_plan.ainvoke({"items": []}))
        assert cleared == {"ok": True, "task_plan": []}
        assert main.task_plan == []

    asyncio.run(scenario())


# ============================================================
# 4. wrap_up 参数上限、blocked 置位与通知格式（原生 + CLI + 空回复）
# ============================================================


def test_wrap_up_limits_blocked_state_and_turn_notifications(monkeypatch, tmp_path):
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr("src.config.CLI_SESSIONS_DIR", tmp_path / "cli-sessions")
    events = _capture_events(monkeypatch)

    async def scenario():
        mgr = SessionManager()
        routed: list[tuple[str, str, str]] = []
        kinds: list[str] = []

        async def fake_route(
            from_session_id: str, to_session_id: str, content: str, *, kind: str = "message", delivery: str = "auto",
        ):
            del delivery
            routed.append((from_session_id, to_session_id, content))
            kinds.append(kind)
            return {"success": True}

        mgr.route_message = fake_route
        child = _make_main("child-w", title="重构路由")
        child.origin_session_id = "origin-w"
        mgr.register_main(child)
        _bind(child)

        wrap_up = next(t for t in create_session_tools(mgr) if t.name == "wrap_up")

        # 上限校验
        assert failure_identity(await wrap_up.ainvoke({"recap": "a" * 301})) == ("invalid_argument", "recap_too_long")
        assert failure_identity(await wrap_up.ainvoke({"recap": "完成", "ask": "q" * 101})) == ("invalid_argument", "ask_too_long")
        assert failure_identity(
            await wrap_up.ainvoke({"recap": "完成", "ask": "下一步？", "actions": ["1", "2", "3"]})
        ) == ("invalid_argument", "too_many_actions")
        assert failure_identity(
            await wrap_up.ainvoke({"recap": "完成", "ask": "下一步？", "actions": ["x" * 25]})
        ) == ("invalid_argument", "action_too_long")
        assert failure_identity(
            await wrap_up.ainvoke({"recap": "完成", "actions": ["继续"]})
        ) == ("invalid_argument", "actions_require_ask")

        # blocked=True 置 awaiting_reply 并推送 awaiting_input
        res = json.loads(await wrap_up.ainvoke({
            "recap": "已迁完 3 个接口并跑过单测。",
            "ask": "是否继续删旧路由？",
            "actions": ["删旧路由", "先保留"],
            "blocked": True,
        }))
        assert res["ok"] is True and child.awaiting_reply is True
        assert child.get_summary()["status"] == "awaiting_input"
        assert child.get_summary()["status_label"] == "等待回答"
        assert any(
            ch == "events" and e["type"] == "session_update" and e["status"] == "awaiting_input"
            for ch, e in events
        )

        # 原生通知：有最终回复时带 recap + 最终回复；空回复时只带 recap 且仍发
        await child._route_unreported_native_text(
            "详细输出正文", reported_to_parent=False, reported_to_origin=False, source="agent:origin-w",
        )
        await child._route_unreported_native_text(
            "", reported_to_parent=False, reported_to_origin=False, source="agent:origin-w",
        )
        assert routed == [
            ("child-w", "origin-w", "已迁完 3 个接口并跑过单测。 详细输出正文"),
            ("child-w", "origin-w", "已迁完 3 个接口并跑过单测。"),
        ]
        assert kinds == ["turn_end", "turn_end"]

        # CLI 通知（SessionHost）：同样支持带摘要和空回复补发
        routed.clear()
        kinds.clear()
        cli_child = _make_main("child-cli-w", title="CLI任务", runtime_kind="cli_codex")
        cli_child.origin_session_id = "origin-w"
        cli_child._turn_wrap_up_recap = "CLI 已完成改动。"
        mgr.register_main(cli_child)
        host = SessionHost(cli_child, append_prompt="", workspace_path=str(tmp_path), session_manager=mgr)
        await host._route_unreported_text("", source="agent:origin-w")
        await host._route_unreported_text("附言", source="agent:origin-w")
        assert routed == [
            ("child-cli-w", "origin-w", "CLI 已完成改动。"),
            ("child-cli-w", "origin-w", "CLI 已完成改动。 附言"),
        ]
        assert kinds == ["turn_end", "turn_end"]

    asyncio.run(scenario())


# ============================================================
# 5. 工具组、组装剔除范围、执行时拒绝与 chat_only 提示段
# ============================================================


def test_tool_groups_assembly_runtime_rejection_and_chat_only_prompt(tmp_path):
    new_tools = {"update_plan", "wrap_up", "dismiss_proposal"}
    assert new_tools.issubset(SUB_SESSION_DISALLOWED_TOOLS)

    # 1. tool_groups_config.json 分组核对
    registry = ToolRegistry(str(TOOL_GROUPS_CONFIG))
    for name in new_tools:
        assert registry.get_tool_group_id(name) == "session_main"

    # 2. ToolAssembler 组装范围
    mgr = SessionManager()
    session_tools = create_session_tools(mgr)

    class StubRegistry:
        def instantiate_all(self, **deps):
            return list(session_tools)

    assembler = ToolAssembler(mgr, StubRegistry())
    main_def = AgentDefinition(agent_type="main", description="m", prompt_template="main", tools=["*"])
    sub_def = AgentDefinition(agent_type="subagent", description="s", prompt_template="subagent", tools=["*"])

    interactive_main_names = {
        t.name for t in assembler.build("main", session_type="main", agent_definition=main_def)
    }
    workflow_main_names = {
        t.name for t in assembler.build("main", session_type="main", is_workflow=True, agent_definition=main_def)
    }
    sub_names = {
        t.name for t in assembler.build("subagent", session_type="sub", interactive_sub=True, agent_definition=sub_def)
    }
    assert new_tools.issubset(interactive_main_names)
    assert new_tools.isdisjoint(workflow_main_names)
    assert new_tools.isdisjoint(sub_names)

    # 3. 执行时拒绝（交互子代理、工作流主会话、定时任务）
    async def check_reject():
        tools_map = {t.name: t for t in session_tools}
        non_interactive_mains = [
            AgentSession(session_id="sub-x", session_type="sub", parent_id="m", runtime_scope="interactive"),
            AgentSession(session_id="wf-m", session_type="main", runtime_scope="workflow"),
        ]
        cron_s = AgentSession(session_id="cron-x", session_type="sub", runtime_scope="interactive")
        cron_s._checkpoint_kind = "cron"
        non_interactive_mains.append(cron_s)

        for caller in non_interactive_mains:
            _bind(caller)
            assert failure_identity(await tools_map["update_plan"].ainvoke({"items": []})) == (
                "permission_denied", "interactive_main_required",
            )
            assert failure_identity(await tools_map["wrap_up"].ainvoke({"recap": "r"})) == (
                "permission_denied", "interactive_main_required",
            )
            assert failure_identity(await tools_map["dismiss_proposal"].ainvoke({"proposal_id": "p1"})) == (
                "permission_denied", "interactive_main_required",
            )

    asyncio.run(check_reject())

    # 4. prompts_config.json 新增 chat_only 提示段
    cfg = json.loads(PROMPTS_CONFIG.read_text(encoding="utf-8"))
    sections = cfg["agents"]["main"]["sections"]
    matches = [s for s in sections if s["name"] == "session_interaction_tools"]
    assert len(matches) == 1
    sec = matches[0]
    assert sec["enabled"] is True and sec["chat_only"] is True and sec["workflow_only"] is False
    assert sec["token_estimate"] == count_text(sec["content"])

    pm = PromptManager(
        config_file=PROMPTS_CONFIG,
        cache_file=tmp_path / "system_prompt.json",
        history_file=tmp_path / "prompt_history.json",
    )
    orch = PromptOrchestrator(pm)
    chat_prompt = orch.build_effective_prompt(include_skills=False, include_rules=False, is_workflow=False)
    wf_prompt = orch.build_effective_prompt(include_skills=False, include_rules=False, is_workflow=True)
    sub_prompt = orch.build_sub_agent_prompt(include_skills=False, include_rules=False)
    assert sec["content"] in chat_prompt
    assert sec["content"] not in wf_prompt
    assert sec["content"] not in sub_prompt


# ============================================================
# 6. 回退清理、_REWIND_STATE 失败恢复与分叉不复制
# ============================================================


def test_rewind_cleans_new_fields_restores_on_failure_and_fork_does_not_copy(monkeypatch, tmp_path):
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr("src.agent.session_lifecycle.SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(config, "SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    events = _capture_events(monkeypatch)

    for key in ("pending_input", "awaiting_reply", "proposals", "task_plan"):
        assert key in _REWIND_STATE

    async def scenario():
        mgr = SessionManager()
        s = _make_main("m-rewind")
        now = datetime.now(timezone.utc)
        s.record = [
            {"id": "msg_00001", "type": "user", "content": "第一轮"},
            {"id": "msg_00002", "type": "assistant", "content": "第一轮答复"},
            {"id": "msg_00003", "type": "user", "content": "第二轮"},
            {"id": "msg_00004", "type": "assistant", "content": "第二轮答复"},
        ]
        s._msg_counter = 4
        s.pending_input = {
            "request_id": "req-rw-1",
            "kind": "question",
            "status": "deferred",
            "created_at": now.isoformat(),
            "question": "确认回退吗？",
            "options": [{"label": "是", "description": ""}, {"label": "否", "description": ""}],
            "multi_select": False,
        }
        s.awaiting_reply = True
        s.task_plan = [{"content": "步骤 1", "status": "in_progress"}]
        s.proposals = [
            {
                "proposal_id": "p-before", "title": "第一轮建议", "summary": "s1", "prompt": "p1",
                "agent_type": None, "model": None, "reasoning_effort": None,
                "workspace": "shared", "branch_hint": None,
                "created_at": now.isoformat(), "expires_at": (now + timedelta(hours=1)).isoformat(),
                "status": "open", "_record_index": 1,
            },
            {
                "proposal_id": "p-after", "title": "第二轮建议", "summary": "s2", "prompt": "p2",
                "agent_type": None, "model": None, "reasoning_effort": None,
                "workspace": "shared", "branch_hint": None,
                "created_at": now.isoformat(), "expires_at": (now + timedelta(hours=1)).isoformat(),
                "status": "open", "_record_index": 3,
            },
        ]
        mgr.register_main(s)
        s.save()

        # 1. 模拟保存失败 -> _REWIND_STATE 无损恢复全部字段
        orig_save = s.save

        def failing_save():
            raise OSError("disk full")

        s.save = failing_save
        try:
            await s.rewind_history("msg_00003")
            raise AssertionError("应当抛出保存失败")
        except Exception as err:
            assert getattr(err, "code", None) == "save_failed"
        s.save = orig_save
        assert s.pending_input is not None and s.pending_input["request_id"] == "req-rw-1"
        assert s.awaiting_reply is True
        assert [p["status"] for p in s.proposals] == ["open", "open"]
        assert s.task_plan == [{"content": "步骤 1", "status": "in_progress"}]

        # 2. 正常回退到第二轮（msg_00003）
        res = await s.rewind_history("msg_00003")
        assert res["success"] is True
        assert s.pending_input is None
        assert s.awaiting_reply is False
        by_id = {p["proposal_id"]: p for p in s.proposals}
        assert by_id["p-before"]["status"] == "open"
        assert by_id["p-after"]["status"] == "withdrawn"
        assert by_id["p-after"]["reason"] == "对话已回退"
        assert any(
            ch == "events" and e["type"] == "user_input_resolved"
            and e["request_id"] == "req-rw-1" and e["status"] == "cancelled"
            for ch, e in events
        )
        assert any(
            ch == "events" and e["type"] == "proposal_updated"
            and e["proposal"]["proposal_id"] == "p-after"
            and e["proposal"]["status"] == "withdrawn"
            for ch, e in events
        )

        # 3. 分叉出的新会话不复制这四个字段
        _stub_validation_ok(monkeypatch)
        monkeypatch.setattr(
            "src.core.model_manager.get_model_manager",
            lambda: SimpleNamespace(
                get_default_model=lambda: "p:m",
                get_default_params=lambda: {},
                get_provider=lambda _pid: {"models": ["m"]},
                get_native_models=lambda: ["p:m"],
                get_all_models=lambda: ["p:m"],
            ),
        )
        monkeypatch.setattr("src.core.llm_client.create_startup_llm", lambda **kwargs: object())
        monkeypatch.setattr(AgentSession, "setup_graph", lambda self, llm=None, tools=None: setattr(self, "compiled_graph", object()))
        monkeypatch.setattr(AgentSession, "start_consumer", lambda self, **kwargs: None)

        fork_res = await mgr.create_main_session(
            agent_type="main",
            model_id="p:m",
            fork_history=ForkHistory(
                source={"session_id": s.session_id, "message_id": "msg_00002"},
                title="分叉会话",
                record=[dict(m) for m in s.record],
                model_params={},
            ),
        )
        assert fork_res["success"] is True
        forked = mgr.sessions[fork_res["session_id"]]
        assert forked.pending_input is None
        assert forked.awaiting_reply is False
        assert forked.proposals == []
        assert forked.task_plan == []

    asyncio.run(scenario())
