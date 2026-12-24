"""Agent 会话编排工具第一期 U2（会话层）：路由放宽、stop_session、check_sub_progress 与 worktree 全链路测试。"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from langchain_core.messages import AIMessage

import src.config as config
from src.agent.session import AgentSession
from src.agent.session_catalog import SessionMetadata
from src.agent.session_manager import SessionManager
from src.core.workspace_manager import WorkspaceManager
from src.extension_api import (
    DelegatedSessionRuntime,
    PROMPT_APPEND,
    SESSION_RESUME,
    SUBAGENTS_DISABLE,
    SessionRuntimeDeclaration,
    TOOLS_INJECT,
)
from src.projects.store import ProjectStore
from src.projects.worktree import load_worktree_info
from src.session.prompt_builder import PromptBuilder
from src.session.tool_assembler import ToolAssembler
from src.session_runtime.host import SessionHost
from src.session_runtime.registry import SessionRuntimeRegistry
from src.storage_retention.archive import archive_unit
from src.storage_retention.service import StorageRetentionService
from src.storage_retention.settings import StorageSettings, StorageSettingsStore
from src.storage_retention.units import discover_chat_units
from tests.test_agent_tools_session_layer import (
    FakeCliAdapter,
    ScriptedModel,
    _configure_agents,
    _configure_models,
    _git,
    _init_git_repo,
    _isolate_storage,
    _make_prompt_manager,
    _make_registry,
    _make_session,
)


# ============================================================
# 4. route_message 放宽边界（方案 3.3 末段）
# ============================================================


def test_route_message_direct_origin_bidirectional_only(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    manager = SessionManager()
    dummy_llm = ScriptedModel(responses=[AIMessage(content="ok")])

    def make_sess(sid: str, **kwargs) -> AgentSession:
        s = _make_session(session_id=sid, **kwargs)
        s.setup_graph(llm=dummy_llm, tools=[])
        manager.register_runtime_session(s)
        return s

    sess_a = make_sess("main-A", session_type="main")
    sess_b = make_sess("main-B", session_type="main", origin_session_id="main-A", origin_depth=1)
    sess_c = make_sess("main-C", session_type="main", origin_session_id="main-B", origin_depth=2)
    sub_b = make_sess("sub-B1", session_type="sub", parent_id="main-B")
    sess_x = make_sess("main-X", session_type="main")

    async def scenario():
        # A <-> B 直接发起关系：双向允许
        assert (await manager.route_message("main-A", "main-B", "hi B"))["success"] is True
        assert (await manager.route_message("main-B", "main-A", "hi A"))["success"] is True

        # B 的子代理 -> A：禁止
        sub_to_a = await manager.route_message("sub-B1", "main-A", "越级")
        assert sub_to_a["success"] is False
        assert "跨委派会话树" in sub_to_a["message"]

        # A <-> C（跨层级孙会话）：禁止
        assert (await manager.route_message("main-A", "main-C", "跨层"))["success"] is False
        assert (await manager.route_message("main-C", "main-A", "跨层"))["success"] is False

        # 无关会话 X <-> A：禁止
        assert (await manager.route_message("main-X", "main-A", "无关"))["success"] is False

        # 同委派树 B <-> sub_B：保持原有规则允许
        assert (await manager.route_message("sub-B1", "main-B", "同树"))["success"] is True

        for s in (sess_a, sess_b, sess_c, sub_b, sess_x):
            s.clear_pending_inbox()

    asyncio.run(scenario())


# ============================================================
# 5. stop_session（方案 3.4）
# ============================================================


def test_stop_session_native_subagent_resumes_and_preserves_followups(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch)
    _configure_models(monkeypatch)

    parent_model = ScriptedModel(responses=[AIMessage(content="ok")])
    sub_model_holder: list[ScriptedModel] = []
    monkeypatch.setattr("src.core.llm_client.create_llm", lambda **_kw: sub_model_holder[0])
    monkeypatch.setattr("src.core.llm_client.create_startup_llm", lambda **_kw: parent_model)

    manager = SessionManager()
    manager.set_builders(PromptBuilder(_make_prompt_manager(tmp_path)), ToolAssembler(manager, _make_registry(manager, tmp_path)))

    async def scenario():
        try:
            gate = asyncio.Event()
            entered = asyncio.Event()
            sub_model = ScriptedModel(
                responses=[AIMessage(content="第一轮结果"), AIMessage(content="续接第二轮成功")],
                gate=gate,
                entered=entered,
            )
            sub_model_holder.append(sub_model)
            parent_id = (await manager.create_main_session(agent_type="main"))["session_id"]
            sub_res = await manager.create_sub_session(
                task_description="慢任务", agent_type="subagent", parent_id=parent_id
            )
            assert sub_res["success"] is True
            sub_id = sub_res["session_id"]
            sub_session = manager.get_session(sub_id)

            await asyncio.wait_for(entered.wait(), timeout=2.0)

            # 往 inbox 放一条待消费消息，并模拟界面待发消息 follow_ups
            await sub_session.enqueue("待丢弃的 inbox 消息", source=f"agent:{parent_id}")
            sub_session.follow_ups.append(
                {"id": "fu-1", "message_id": "msg-fu-1", "content": "保留的用户界面待发消息", "state": "queued"}
            )

            # 停止本轮（解除 gate 让流退出并观察 _abort_requested）
            async def release_soon():
                await asyncio.sleep(0.02)
                gate.set()

            release_task = asyncio.create_task(release_soon())
            stop_res = await manager.stop_session(sub_id, caller_session_id=parent_id)
            await release_task

            assert stop_res["success"] is True
            assert stop_res["cleared_inbox_count"] == 1
            assert sub_session.status != "error"
            assert sub_session.status == "completed"
            assert sub_session._native_inbox_closed is False
            # 界面待发消息未被删
            assert any(item.get("content") == "保留的用户界面待发消息" for item in sub_session.follow_ups)

            # 用 send_message 续接成功
            sub_model.gate = None
            sub_model.entered = None
            routed = await manager.route_message(parent_id, sub_id, "继续下一步")
            assert routed["success"] is True
            await asyncio.wait_for(sub_session.inbox.join(), timeout=2.0)
            assert sub_session.get_last_assistant_message() == "续接第二轮成功"
            assert sub_session.status == "completed"
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_stop_session_cli_interruptible_non_interruptible_and_permission(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "CLI_AGENT_SESSIONS_ENABLED", True)
    fake_bin = tmp_path / "fake-claude"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    _configure_models(
        monkeypatch,
        {
            "claude": {
                "name": "Claude CLI",
                "provider_type": "cli_agent",
                "cli": "claude",
                "cli_path": str(fake_bin),
                "models": ["sonnet"],
            },
            "codex": {
                "name": "Codex CLI",
                "provider_type": "cli_agent",
                "cli": "codex",
                "cli_path": str(fake_bin),
                "models": ["gpt-5"],
            },
        },
    )

    class _DummyCliRuntime:
        def __init__(self, host, startup):
            self.host = host
            self.startup = startup

        async def run_turn(self, content: str) -> str:
            return content

        async def interrupt(self) -> None:
            pass

        async def close(self) -> None:
            pass

    registry = SessionRuntimeRegistry(owner_is_running=lambda _pid: True)
    registry.register_plugin(
        "test-cli",
        [
            SessionRuntimeDeclaration(
                kind="cli_claude",
                label="Claude",
                cli="claude",
                executables=("claude",),
                usage_accounting="subscription",
                capabilities=frozenset({PROMPT_APPEND, TOOLS_INJECT, SUBAGENTS_DISABLE, SESSION_RESUME}),
                execution=DelegatedSessionRuntime(create=_DummyCliRuntime, probe=AsyncMock(return_value={"ok": True})),
            ),
        ],
    )

    manager = SessionManager()
    manager._extension_manager = SimpleNamespace(session_runtime_registry=registry)

    async def scenario():
        try:
            parent = AgentSession(session_id="main-owner", session_type="main")
            other = AgentSession(session_id="main-other", session_type="main")
            manager.register_runtime_session(parent)
            manager.register_runtime_session(other)

            # 1) 支持中断的 CLI 子代理：停止后状态不为 error，且能通过 send_message 续接
            started = asyncio.Event()
            turns: list[str] = []

            async def interruptible_run(adapter, content: str) -> str:
                turns.append(content)
                if len(turns) == 1:
                    cli_sub.external_session_id = "ext-cli-sub-1"
                    started.set()
                    await adapter.interrupted.wait()
                    raise asyncio.CancelledError()
                return f"续接完成:{content}"

            cli_sub = _make_session(
                session_id="cli-sub-1",
                session_type="sub",
                parent_id="main-owner",
                workspace_path=str(tmp_path),
                runtime_kind="cli_claude",
            )
            cli_sub.model_id = "claude:sonnet"
            adapter_ok = FakeCliAdapter(run_fn=interruptible_run)
            host_ok = SessionHost(
                cli_sub,
                append_prompt="",
                workspace_path=str(tmp_path),
                session_manager=manager,
                interruptible=True,
            )
            host_ok.check_available = lambda: None
            host_ok.check_provider = lambda: None
            cli_sub.attach_delegate_runtime(adapter_ok, host=host_ok, tools=[], kind="cli_claude")
            manager.register_runtime_session(cli_sub)
            cli_sub.start_consumer()

            # 权限检查：非发起方不能停止
            denied = await manager.stop_session("cli-sub-1", caller_session_id="main-other")
            assert denied["success"] is False
            assert denied["code"] == "permission_denied"

            first_turn = asyncio.create_task(cli_sub.send_message("第一轮任务"))
            await asyncio.wait_for(started.wait(), timeout=2.0)

            stopped = await manager.stop_session("cli-sub-1", caller_session_id="main-owner")
            await asyncio.wait_for(first_turn, timeout=2.0)
            assert stopped["success"] is True
            assert cli_sub.status != "error"
            assert cli_sub.status == "completed"

            # 用 send_message 续接
            resumed = await manager.route_message("main-owner", "cli-sub-1", "续接指令")
            assert resumed["success"] is True, f"CLI 续接失败: {resumed}"
            await asyncio.wait_for(cli_sub.inbox.join(), timeout=2.0)
            assert len(turns) == 2 and "续接指令" in turns[1]
            assert cli_sub.status == "completed"

            # 2) 不支持中断的 CLI 会话 -> 拒绝并说明原因
            cli_no_int = _make_session(
                session_id="cli-sub-2",
                session_type="sub",
                parent_id="main-owner",
                runtime_kind="cli_codex",
            )
            adapter_no = FakeCliAdapter(run_fn=lambda _a, _c: asyncio.sleep(0, result="ok"))
            host_no = SessionHost(
                cli_no_int,
                append_prompt="",
                workspace_path=str(tmp_path),
                session_manager=manager,
                interruptible=False,
            )
            host_no.check_available = lambda: None
            host_no.check_provider = lambda: None
            cli_no_int.attach_delegate_runtime(adapter_no, host=host_no, tools=[], kind="cli_codex")
            manager.register_runtime_session(cli_no_int)

            rejected = await manager.stop_session("cli-sub-2", caller_session_id="main-owner")
            assert rejected["success"] is False
            assert rejected["code"] == "interrupt_not_supported"
            assert "不支持中断" in rejected["message"]
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


# ============================================================
# 6. check_sub_progress 扩展（方案 3.2）
# ============================================================


def test_check_sub_progress_guard_listing_main_target_and_awaiting_approval(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    manager = SessionManager()

    # 构造审批管理器替身
    pending_req = SimpleNamespace(session_id="orig-1", status="pending")
    manager._approval_manager = SimpleNamespace(pending_approvals={"req-1": pending_req})

    caller = _make_session(session_id="caller-1", session_type="main")
    other = _make_session(session_id="other-1", session_type="main")
    own_sub = _make_session(session_id="sub-own", session_type="sub", parent_id="caller-1", status="completed")
    other_sub = _make_session(session_id="sub-other", session_type="sub", parent_id="other-1", status="completed")
    own_orig = _make_session(
        session_id="orig-1",
        session_type="main",
        origin_session_id="caller-1",
        origin_depth=1,
        status="running",
    )
    own_orig.record.append({"type": "assistant", "content": "这是被发起会话最近一轮的最终回复"})
    other_orig = _make_session(
        session_id="orig-other",
        session_type="main",
        origin_session_id="other-1",
        origin_depth=1,
        status="running",
    )
    for s in (caller, other, own_sub, other_sub, own_orig, other_orig):
        manager.register_runtime_session(s)

    async def scenario():
        # 1) 查看别人的会话被拒绝
        denied_sub = await manager.check_sub_progress(session_id="sub-other", caller_session_id="caller-1")
        assert denied_sub["success"] is False
        assert denied_sub["code"] == "permission_denied"

        denied_orig = await manager.check_sub_progress(session_id="orig-other", caller_session_id="caller-1")
        assert denied_orig["success"] is False
        assert denied_orig["code"] == "permission_denied"

        # 2) 留空时列出自己的子代理和直接发起的会话
        listed = await manager.check_sub_progress(session_id="", caller_session_id="caller-1")
        assert listed["success"] is True
        listed_ids = {item["session_id"] for item in listed["sessions"]}
        assert listed_ids == {"sub-own", "orig-1"}

        # 3) 等待审批（ApprovalManager 有待审批请求）-> status_label="等待审批"，且指定主会话即使 wait_for="none" 也附 final_output
        waiting_view = await manager.check_sub_progress(
            session_id="orig-1", wait_for="none", caller_session_id="caller-1"
        )
        assert waiting_view["success"] is True
        item = waiting_view["sessions"][0]
        assert item["awaiting_approval"] is True
        assert item["status"] == "awaiting_approval"
        assert item["status_label"] == "等待审批"
        assert item["turn_finished"] is False
        assert item["final_output"] == "这是被发起会话最近一轮的最终回复"

        # wait_for="terminal_or_attention" 在等审批时立即以 attention_required 返回
        attn = await manager.check_sub_progress(
            session_id="orig-1", wait_for="terminal_or_attention", timeout_seconds=1.0, caller_session_id="caller-1"
        )
        assert attn["wait_outcome"] == "attention_required"
        assert attn["attention_required"] is True

        # 4) 审批结束后，主会话无运行且队列空 -> turn_finished=True，terminal=True，仍带 final_output
        pending_req.status = "approved"
        done_view = await manager.check_sub_progress(
            session_id="orig-1", wait_for="terminal_or_attention", timeout_seconds=1.0, caller_session_id="caller-1"
        )
        assert done_view["wait_outcome"] == "terminal"
        assert done_view["terminal"] is True
        assert done_view["sessions"][0]["turn_finished"] is True
        assert done_view["sessions"][0]["awaiting_approval"] is False
        assert done_view["sessions"][0]["final_output"] == "这是被发起会话最近一轮的最终回复"

        # 5) 待恢复工具调用（pending_tool_resolutions）同样标为等待审批
        own_sub.pending_tool_resolutions["call-1"] = {"name": "ask_user", "metadata": {}}
        tool_wait = await manager.check_sub_progress(session_id="sub-own", caller_session_id="caller-1")
        assert tool_wait["sessions"][0]["awaiting_approval"] is True
        assert tool_wait["sessions"][0]["status_label"] == "等待审批"

    asyncio.run(scenario())


# ============================================================
# 7. Worktree：shared / 并行修改 / 拒绝 / 链式 / 两条删除路径
# ============================================================


def test_worktree_shared_parallel_rejections_chain_and_deletions(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch)
    _configure_models(monkeypatch)
    monkeypatch.setattr("src.core.llm_client.create_llm", lambda **_kw: ScriptedModel(responses=[AIMessage(content="ok")]))
    monkeypatch.setattr("src.core.llm_client.create_startup_llm", lambda **_kw: ScriptedModel(responses=[AIMessage(content="ok")]))
    monkeypatch.setattr(AgentSession, "start_consumer", lambda _self, **_kw: None)

    repo = tmp_path / "git_proj"
    base_sha = _init_git_repo(repo)
    non_git_dir = tmp_path / "plain_dir"
    non_git_dir.mkdir()
    empty_git = tmp_path / "empty_git"
    _init_git_repo(empty_git, with_commit=False)

    store = ProjectStore(tmp_path)
    proj = store.add(str(repo), name="GitProj")
    monkeypatch.setattr("src.projects.store.get_project_store", lambda: store)

    manager = SessionManager()
    manager._workspace_manager = WorkspaceManager(tmp_path / "workspaces")
    manager.set_builders(PromptBuilder(_make_prompt_manager(tmp_path)), ToolAssembler(manager, _make_registry(manager, tmp_path)))

    async def scenario():
        try:
            # 1) 非 git 目录 / 空 git 仓库 / 托管无项目目录 -> 选 worktree 均拒绝
            non_git_sess = (await manager.create_main_session(agent_type="main", workspace_path=str(non_git_dir)))["session_id"]
            r_nongit = await manager.start_session(
                caller_session_id=non_git_sess, title="x", prompt="p", workspace="worktree"
            )
            assert r_nongit["success"] is False and "Git" in r_nongit["message"]

            empty_sess = (await manager.create_main_session(agent_type="main", workspace_path=str(empty_git)))["session_id"]
            r_empty = await manager.start_session(
                caller_session_id=empty_sess, title="x", prompt="p", workspace="worktree"
            )
            assert r_empty["success"] is False and "提交" in r_empty["message"]

            no_proj_sess = (await manager.create_main_session(agent_type="main"))["session_id"]
            r_noproj = await manager.start_session(
                caller_session_id=no_proj_sess, title="x", prompt="p", workspace="worktree"
            )
            assert r_noproj["success"] is False

            # shared 从无项目会话发起 -> 使用独立托管目录，无 project_id
            r_shared_noproj = await manager.start_session(
                caller_session_id=no_proj_sess, title="无项目共享", prompt="p", workspace="shared"
            )
            assert r_shared_noproj["success"] is True
            sh_noproj = manager.get_session(r_shared_noproj["session_id"])
            assert sh_noproj.project_id is None
            assert sh_noproj.workspace_path != manager.get_session(no_proj_sess).workspace_path

            # 2) worktree 目录与 WorkspaceManager.base_dir 重叠 -> 拒绝
            root_sess_id = (
                await manager.create_main_session(agent_type="main", workspace_path=str(repo), project_id=proj.id)
            )["session_id"]
            orig_wm = manager._workspace_manager
            manager._workspace_manager = WorkspaceManager(tmp_path)  # base_dir 包含 data/worktrees
            r_overlap = await manager.start_session(
                caller_session_id=root_sess_id, title="重叠", prompt="p", workspace="worktree"
            )
            assert r_overlap["success"] is False
            assert r_overlap["code"] == "worktree_overlap"
            manager._workspace_manager = orig_wm

            # 3) 在 git 项目里开两个 worktree 会话，并行改同一个文件互不影响，均留在原项目分组
            w1_res = await manager.start_session(
                caller_session_id=root_sess_id, title="并行1", prompt="p1", workspace="worktree", branch_hint="feat-a"
            )
            w2_res = await manager.start_session(
                caller_session_id=root_sess_id, title="并行2", prompt="p2", workspace="worktree", branch_hint="feat-b"
            )
            assert w1_res["success"] is True and w2_res["success"] is True
            w1 = manager.get_session(w1_res["session_id"])
            w2 = manager.get_session(w2_res["session_id"])
            assert w1.project_id == proj.id and w2.project_id == proj.id
            assert w1_res["git_branch"].startswith("df/feat-a-")
            assert w2_res["git_branch"].startswith("df/feat-b-")

            (Path(w1.workspace_path) / "app.txt").write_text("from w1\n", encoding="utf-8")
            _git(Path(w1.workspace_path), "add", "app.txt")
            _git(Path(w1.workspace_path), "commit", "-m", "w1 edit")
            w1_head = _git(Path(w1.workspace_path), "rev-parse", "HEAD")
            assert w1_head != base_sha

            (Path(w2.workspace_path) / "app.txt").write_text("from w2\n", encoding="utf-8")
            assert (Path(w1.workspace_path) / "app.txt").read_text(encoding="utf-8") == "from w1\n"
            assert (repo / "app.txt").read_text(encoding="utf-8") == "base\n"

            # 4) worktree 会话发起 shared -> 用原项目目录 repo_path 并继承 project_id
            w1.clear_pending_inbox()
            sh_from_wt = await manager.start_session(
                caller_session_id=w1.session_id, title="回到主目录", prompt="p", workspace="shared"
            )
            assert sh_from_wt["success"] is True
            sh_from_wt_sess = manager.get_session(sh_from_wt["session_id"])
            assert Path(sh_from_wt_sess.workspace_path).resolve() == repo.resolve()
            assert sh_from_wt_sess.project_id == proj.id

            # 5) 链式 worktree：w1 -> w3，w3 基线为 w1 当前 HEAD 提交（非主仓库旧提交）
            w3_res = await manager.start_session(
                caller_session_id=w1.session_id, title="链式分支", prompt="p3", workspace="worktree", branch_hint="chain"
            )
            assert w3_res["success"] is True
            w3 = manager.get_session(w3_res["session_id"])
            assert w3.worktree["base_commit"] == w1_head
            assert (Path(w3.workspace_path) / "app.txt").read_text(encoding="utf-8") == "from w1\n"
            assert w3.project_id == proj.id

            # 6) 删除发起方不影响被发起会话，反过来也不影响；单删移除 worktree，有新提交留分支、无新提交删分支
            w1_path = Path(w1.workspace_path)
            w1_branch = w1.worktree["branch"]
            w3_path = Path(w3.workspace_path)
            w3_branch = w3.worktree["branch"]
            w2_path = Path(w2.workspace_path)
            w2_branch = w2.worktree["branch"]

            # 先删 w1（有新提交）-> w3 仍在，w1 worktree 移除、分支保留
            del_w1 = await manager._delete_session_record(w1.session_id, cancel_active=True)
            assert del_w1["success"] is True
            assert not w1_path.exists()
            assert load_worktree_info(tmp_path / "worktrees", w1.session_id) is None
            assert _git(repo, "branch", "--list", w1_branch) != ""
            assert manager.get_session(w3.session_id) is not None
            assert w3_path.is_dir()

            # 再删 w3（无新提交）-> w3 worktree 移除、分支删除
            del_w3 = await manager._delete_session_record(w3.session_id, cancel_active=True)
            assert del_w3["success"] is True
            assert not w3_path.exists()
            assert _git(repo, "branch", "--list", w3_branch) == ""

            # 删 root_sess_id 不牵连 w2
            del_root = await manager._delete_session_record(root_sess_id, cancel_active=True)
            assert del_root["success"] is True
            assert manager.get_session(w2.session_id) is not None
            assert w2_path.is_dir()
            # 清理 w2
            await manager._delete_session_record(w2.session_id, cancel_active=True)
            assert not w2_path.exists()
            assert _git(repo, "branch", "--list", w2_branch) == ""
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_worktree_archive_preserves_and_archive_expiration_cleans_up(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch)
    _configure_models(monkeypatch)
    monkeypatch.setattr("src.core.llm_client.create_llm", lambda **_kw: ScriptedModel(responses=[AIMessage(content="ok")]))
    monkeypatch.setattr("src.core.llm_client.create_startup_llm", lambda **_kw: ScriptedModel(responses=[AIMessage(content="ok")]))
    monkeypatch.setattr(AgentSession, "start_consumer", lambda _self, **_kw: None)

    repo = tmp_path / "archive_repo"
    _init_git_repo(repo)
    manager = SessionManager()
    manager._workspace_manager = WorkspaceManager(tmp_path / "workspaces")
    manager.set_builders(PromptBuilder(_make_prompt_manager(tmp_path)), ToolAssembler(manager, _make_registry(manager, tmp_path)))

    async def scenario():
        try:
            root_id = (await manager.create_main_session(agent_type="main", workspace_path=str(repo)))["session_id"]

            # 建两个 worktree 会话：wt_keep 有新提交，wt_drop 无新提交
            r_keep = await manager.start_session(
                caller_session_id=root_id, title="保留分支", prompt="p1", workspace="worktree", branch_hint="keep"
            )
            r_drop = await manager.start_session(
                caller_session_id=root_id, title="删除分支", prompt="p2", workspace="worktree", branch_hint="drop"
            )
            assert r_keep["success"] is True and r_drop["success"] is True

            s_keep = manager.get_session(r_keep["session_id"])
            s_drop = manager.get_session(r_drop["session_id"])
            keep_path = Path(s_keep.workspace_path)
            drop_path = Path(s_drop.workspace_path)
            keep_branch = s_keep.worktree["branch"]
            drop_branch = s_drop.worktree["branch"]

            # 在 keep worktree 里提交一次改动
            (keep_path / "app.txt").write_text("archived commit\n", encoding="utf-8")
            _git(keep_path, "add", "app.txt")
            _git(keep_path, "commit", "-m", "keep me")

            # 把两个会话的 updated_at 设为很早并落盘，以便归档与到期清理
            old_ts = (datetime.now(timezone.utc) - timedelta(days=90)).isoformat()
            for s in (s_keep, s_drop):
                s.clear_pending_inbox()
                s.record.append({"type": "user", "content": "hi"})
                s.updated_at = old_ts
                await s.async_save(force=True)

            # 归档两个会话
            archive_dir = tmp_path / "archive"
            manager._session_catalog.upsert_session(s_keep)
            manager._session_catalog.upsert_session(s_drop)
            now_utc = datetime.now(timezone.utc)
            discovered, _ = discover_chat_units(
                list(manager._session_catalog.values()),
                task_headers=(),
                cutoff=now_utc,
            )
            units = {sid: u for u in discovered for sid in u.session_ids}
            archive_unit(units[s_keep.session_id], data_dir=tmp_path, archive_dir=archive_dir, cutoff=now_utc, now=now_utc)
            archive_unit(units[s_drop.session_id], data_dir=tmp_path, archive_dir=archive_dir, cutoff=now_utc, now=now_utc)
            manager.forget_removed_sessions([s_keep.session_id, s_drop.session_id])

            # 归档后 worktree 和分支都保留
            assert keep_path.is_dir() and drop_path.is_dir()
            assert _git(repo, "branch", "--list", keep_branch) != ""
            assert _git(repo, "branch", "--list", drop_branch) != ""

            # 归档到期删除（通过 StorageRetentionService.run_once 走真实 _clear_runtime_data 路径）
            settings_store = StorageSettingsStore(tmp_path / "storage_settings.json")
            settings_store.save(
                StorageSettings(
                    chat_auto_archive=False,
                    chat_auto_delete=True,
                    chat_delete_days=30,
                    workflow_auto_archive=False,
                    workflow_auto_delete=False,
                )
            )
            retention = StorageRetentionService(
                settings_store=settings_store,
                session_manager=manager,
                data_dir=tmp_path,
                archive_dir=archive_dir,
            )
            stats = await retention.run_once(trigger="manual")
            assert stats["deleted"] >= 2

            # 到期删除后：两个 worktree 目录和记录都移除；keep 分支保留，drop 分支删除
            assert not keep_path.exists()
            assert not drop_path.exists()
            assert load_worktree_info(tmp_path / "worktrees", s_keep.session_id) is None
            assert load_worktree_info(tmp_path / "worktrees", s_drop.session_id) is None
            assert _git(repo, "branch", "--list", keep_branch) != ""
            assert _git(repo, "branch", "--list", drop_branch) == ""
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_listing_sessions_only_refreshes_unloaded_interactive_main_entries(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch)
    _configure_models(monkeypatch)

    interactive_sess = _make_session(
        session_id="int00001",
        session_type="main",
        origin_session_id="root0001",
        origin_depth=1,
        project_id="proj-int",
        workspace_mode="shared",
    )
    interactive_sess.runtime_scope = "interactive"
    interactive_sess.save()

    workflow_sess = _make_session(
        session_id="wf000001",
        session_type="main",
        project_id=None,
    )
    workflow_sess.runtime_scope = "workflow"
    workflow_sess.save()

    manager = SessionManager()
    manager._session_catalog._entries["int00001"] = SessionMetadata(
        session_id="int00001",
        session_type="main",
        parent_id=None,
        status="running",
        task="",
        created_at=interactive_sess.created_at,
        updated_at=interactive_sess.updated_at,
        message_count=0,
        last_message="",
        agent_type="main",
        runtime_scope="interactive",
        persisted_status="running",
        model_fields_loaded=False,
    )
    manager._session_catalog._entries["wf000001"] = SessionMetadata(
        session_id="wf000001",
        session_type="main",
        parent_id=None,
        status="completed",
        task="",
        created_at=workflow_sess.created_at,
        updated_at=workflow_sess.updated_at,
        message_count=0,
        last_message="",
        agent_type="main",
        runtime_scope="workflow",
        persisted_status="completed",
        model_fields_loaded=False,
    )

    refreshed_ids: list[str] = []
    orig_refresh = manager._session_catalog.refresh

    def spy_refresh(sessions_dir, session_id):
        refreshed_ids.append(session_id)
        return orig_refresh(sessions_dir, session_id)

    monkeypatch.setattr(manager._session_catalog, "refresh", spy_refresh)

    summaries = {item["session_id"]: item for item in manager.get_session_summaries()}
    assert refreshed_ids == ["int00001"]
    assert summaries["int00001"]["origin_session_id"] == "root0001"
    assert summaries["int00001"]["project_id"] == "proj-int"
    assert manager._session_catalog.get("int00001").model_fields_loaded is True
    assert manager._session_catalog.get("wf000001").model_fields_loaded is False

    refreshed_ids.clear()
    main_summaries = {item["session_id"]: item for item in manager.get_main_session_summaries()}
    assert refreshed_ids == []
    assert "wf000001" in main_summaries
    assert manager._session_catalog.get("wf000001").model_fields_loaded is False
