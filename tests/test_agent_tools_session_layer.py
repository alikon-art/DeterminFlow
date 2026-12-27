"""Agent 会话编排工具第一期 U2（会话层）单元测试。

覆盖方案第 3、8 节“会话”“标签与上限”“worktree”全部核心行为：
1. 跨单元字段（会话文件、SessionMetadata 索引刷新、get_summary、列表/详情 API、侧栏新会话 project_id）
2. start_session（上下文隔离、首轮自动开始、校验、回滚、层级与并发上限、工具组/桥/提示）
3. 被发起会话通知（原生/CLI、发起方触发才通知、不重复、不沿链路传导、冷激活/已删除丢弃）
4. route_message 放宽范围（仅直接发起方与被发起会话双向）
5. stop_session（原生/CLI 可中断续接、不可中断拒绝、状态不为 error、保留界面待发消息、权限校验）
6. check_sub_progress 扩展（调用方校验、留空列表、主会话本轮结束与最终回复、等待审批标注）
7. worktree 全链路（shared/worktree、并行改同一文件、各种拒绝、链式 worktree、单删与归档到期清理）
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field

import src.config as config
import src.agent.definition as agent_def_mod
import src.agent.session as session_mod
import src.agent.session_lifecycle as lifecycle_mod
from src.agent.config_manager import AgentConfigManager
from src.agent.session import AgentSession
from src.agent.session_catalog import SessionMetadata
from src.agent.session_manager import SessionManager
from src.session.tool_assembler import ToolAssembler
from src.cli_agent.tool_bridge_policy import NOT_BRIDGED_TOOLS, bridged_tools
from src.core.workspace_manager import WorkspaceManager
from src.extension_api import (
    DelegatedSessionRuntime,
    PROMPT_APPEND,
    SESSION_RESUME,
    SUBAGENTS_DISABLE,
    SessionRuntimeDeclaration,
    TOOLS_INJECT,
)
from src.mcp.tool_adapter import create_session_tools
from src.projects.store import ProjectStore
from src.projects.worktree import load_worktree_info
from src.prompts.manager import PromptManager
from src.session.context import get_session_context, set_session_context
from src.session.prompt_builder import PromptBuilder
from src.session_runtime.host import SessionHost
from src.session_runtime.registry import SessionRuntimeRegistry
from src.storage_retention.archive import archive_unit
from src.storage_retention.service import StorageRetentionService
from src.storage_retention.settings import StorageSettings, StorageSettingsStore
from src.storage_retention.units import TaskHeaders, discover_chat_units
from src.tools.registry import ToolRegistry
from src.web.api_routes import router as api_router


class ScriptedModel(BaseChatModel):
    responses: list[AIMessage]
    position: int = 0
    received_messages: list[list] = Field(default_factory=list)
    observed_ctx_session_ids: list[str] = Field(default_factory=list)
    gate: Any = None
    entered: Any = None

    @property
    def _llm_type(self) -> str:
        return "scripted-u2-test"

    def bind_tools(self, tools, **kwargs):
        return self

    def _next(self) -> AIMessage:
        idx = min(self.position, len(self.responses) - 1)
        self.position += 1
        return self.responses[idx]

    def _record_ctx(self, messages) -> None:
        self.received_messages.append(list(messages))
        self.observed_ctx_session_ids.append(str(get_session_context().get("session_id") or ""))

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self._record_ctx(messages)
        return ChatResult(generations=[ChatGeneration(message=self._next())])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        self._record_ctx(messages)
        response = self._next()
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=response.content,
                tool_call_chunks=[
                    {
                        "id": call["id"],
                        "name": call["name"],
                        "index": index,
                        "args": json.dumps(call["args"], ensure_ascii=False),
                    }
                    for index, call in enumerate(response.tool_calls)
                ],
            )
        )

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        self._record_ctx(messages)
        response = self._next()
        if self.entered is not None:
            self.entered.set()
        if self.gate is not None:
            # Yield one chunk first so abort check runs inside astream_events
            yield ChatGenerationChunk(message=AIMessageChunk(content="处理中..."))
            await self.gate.wait()
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=response.content,
                tool_call_chunks=[
                    {
                        "id": call["id"],
                        "name": call["name"],
                        "index": index,
                        "args": json.dumps(call["args"], ensure_ascii=False),
                    }
                    for index, call in enumerate(response.tool_calls)
                ],
            )
        )


class StubModelManager:
    def __init__(self, providers: dict[str, dict[str, Any]], default_model: str = "glm:glm-5"):
        self._providers = providers
        self._default_model = default_model

    def get_all_models(self) -> list[str]:
        result: list[str] = []
        for pid, cfg in self._providers.items():
            for name in cfg.get("models", []):
                result.append(f"{pid}:{name}")
        return result

    def get_native_models(self) -> list[str]:
        return [
            mid
            for mid in self.get_all_models()
            if self._providers[mid.split(":", 1)[0]].get("provider_type") != "cli_agent"
        ]

    def get_default_model(self) -> str:
        return self._default_model

    def get_provider(self, provider_id: str) -> dict[str, Any] | None:
        return self._providers.get(provider_id)

    def get_default_params(self) -> dict[str, Any]:
        return {"temperature": 0.7}

    def get_model_capabilities(self, model_id: str) -> dict[str, Any]:
        pid = model_id.split(":", 1)[0]
        provider = self._providers.get(pid, {})
        ptype = provider.get("provider_type", "openai")
        if ptype == "cli_agent":
            return {"provider_type": ptype, "model_params": {}, "reasoning_efforts": ["low", "high"]}
        return {
            "provider_type": ptype,
            "model_params": {"temperature": 0.7},
            "reasoning_efforts": ["off", "low", "medium", "high"],
        }

    def get_model_info(self, model_id: str | None) -> dict[str, Any]:
        return {"max_context_tokens": 128000}


def _make_session(
    session_id: str,
    *,
    session_type: str = "main",
    agent_type: str | None = None,
    parent_id: str | None = None,
    workspace_path: str | None = None,
    custom_title: str | None = None,
    origin_session_id: str | None = None,
    origin_depth: int = 0,
    project_id: str | None = None,
    workspace_mode: str | None = None,
    worktree: dict[str, str] | None = None,
    runtime_kind: str | None = None,
    status: str | None = None,
) -> AgentSession:
    s = AgentSession(
        session_id=session_id,
        session_type=session_type,
        agent_type=agent_type or ("main" if session_type == "main" else "subagent"),
        parent_id=parent_id,
        workspace_path=workspace_path,
    )
    if custom_title is not None:
        s.custom_title = custom_title
    if origin_session_id is not None:
        s.origin_session_id = origin_session_id
    s.origin_depth = origin_depth
    if project_id is not None:
        s.project_id = project_id
    if workspace_mode is not None:
        s.workspace_mode = workspace_mode
    if worktree is not None:
        s.worktree = dict(worktree)
    if runtime_kind is not None:
        s.runtime_kind = runtime_kind
    if status is not None:
        s.status = status
    return s


class FakeCliAdapter:
    def __init__(self, *, run_fn, interrupt_fn=None):
        self._run_fn = run_fn
        self._interrupt_fn = interrupt_fn
        self.interrupted = asyncio.Event()
        self.closed = False

    async def run_turn(self, content: str) -> str:
        return await self._run_fn(self, content)

    async def interrupt(self) -> None:
        self.interrupted.set()
        if self._interrupt_fn is not None:
            await self._interrupt_fn(self)

    async def close(self) -> None:
        self.closed = True


def _isolate_storage(tmp_path: Path, monkeypatch) -> Path:
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    workspaces_dir = tmp_path / "workspaces"
    workspaces_dir.mkdir(parents=True, exist_ok=True)
    cli_dir = tmp_path / "cli_sessions"
    cli_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(config, "CODING_WORKSPACE_BASE", str(workspaces_dir))
    monkeypatch.setattr(config, "CLI_SESSIONS_DIR", cli_dir)
    monkeypatch.setattr(session_mod, "SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(lifecycle_mod, "SESSIONS_DIR", sessions_dir)
    return sessions_dir


def _configure_agents(tmp_path: Path, monkeypatch, agents: dict[str, dict[str, Any]] | None = None) -> AgentConfigManager:
    cfg_path = tmp_path / "agents_config.json"
    payload = agents or {
        "main": {
            "description": "main agent",
            "prompt_template": "main",
            "tools": ["*"],
            "available_for_sub_session": True,
        },
        "subagent": {
            "description": "sub agent",
            "prompt_template": "subagent",
            "tools": ["*"],
            "available_for_sub_session": True,
        },
        "researcher": {
            "description": "research agent",
            "prompt_template": "subagent",
            "tools": ["*"],
            "available_for_sub_session": False,
        },
    }
    cfg_path.write_text(json.dumps({"agents": payload}, ensure_ascii=False), encoding="utf-8")
    mgr = AgentConfigManager(cfg_path)
    monkeypatch.setattr(agent_def_mod, "_agent_config_manager", mgr)
    return mgr


def _configure_models(monkeypatch, providers: dict[str, dict[str, Any]] | None = None) -> StubModelManager:
    stub = StubModelManager(
        providers
        or {
            "glm": {
                "name": "GLM",
                "provider_type": "openai",
                "base_url": "https://example.invalid/v1",
                "api_key": "test-key",
                "models": ["glm-5"],
            }
        }
    )
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: stub)
    return stub


def _make_prompt_manager(tmp_path: Path) -> PromptManager:
    prompts_path = tmp_path / "prompts_config.json"
    prompts_path.write_text(
        json.dumps(
            {
                "agents": {
                    "main": {
                        "sections": [
                            {"name": "intro", "content": "MAIN INTRO", "enabled": True, "order": 0},
                            {"name": "multi_agent", "content": "委派说明", "enabled": True, "order": 1},
                        ]
                    },
                    "subagent": {
                        "sections": [
                            {"name": "intro", "content": "SUB INTRO", "enabled": True, "order": 0}
                        ]
                    },
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return PromptManager(prompts_path, tmp_path / "cache.json", tmp_path / "history.json")


def _make_registry(manager: SessionManager, tmp_path: Path) -> ToolRegistry:
    groups_path = Path(__file__).resolve().parents[1] / "config" / "tool_groups_config.json"
    registry = ToolRegistry(groups_path)
    for tool in create_session_tools(manager):
        registry.register_from_structured_tool(tool)
    return registry


def _git(repo: Path, *args: str) -> str:
    env = os.environ.copy()
    env.update(
        {
            "GIT_AUTHOR_NAME": "Test User",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test User",
            "GIT_COMMITTER_EMAIL": "test@example.com",
            "GIT_TERMINAL_PROMPT": "0",
            "LC_ALL": "C",
        }
    )
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return completed.stdout.strip()


def _init_git_repo(repo: Path, *, with_commit: bool = True) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    if not with_commit:
        return ""
    (repo / "app.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "app.txt")
    _git(repo, "commit", "-m", "initial commit")
    return _git(repo, "rev-parse", "HEAD")


def _make_api_client(manager: SessionManager) -> TestClient:
    app = FastAPI()
    app.include_router(api_router)
    app.state.session_manager = manager
    app.state.llm = None
    app.state.session_runtime_registry = SessionRuntimeRegistry(owner_is_running=lambda _pid: True)
    return TestClient(app)


# ============================================================
# 1. 跨单元字段、索引刷新与侧栏新会话 project_id（方案 3.8）
# ============================================================


def test_metadata_fields_across_file_summary_list_detail_and_reload(tmp_path, monkeypatch):
    sessions_dir = _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch)
    _configure_models(monkeypatch)
    repo = tmp_path / "repo"
    base_sha = _init_git_repo(repo)

    wt_dir = tmp_path / "worktrees" / "wt000001"
    _git(repo, "worktree", "add", "-b", "df/demo-wt000001", str(wt_dir), base_sha)

    manager = SessionManager()
    wt_session = _make_session(
        session_id="wt000001",
        session_type="main",
        agent_type="main",
        custom_title="Worktree 任务",
        workspace_path=str(wt_dir),
        origin_session_id="root0001",
        origin_depth=1,
        project_id="proj-1",
        workspace_mode="worktree",
        worktree={
            "path": str(wt_dir),
            "branch": "df/demo-wt000001",
            "base_commit": base_sha,
            "repo_path": str(repo),
        },
    )
    shared_session = _make_session(
        session_id="sh000001",
        session_type="main",
        agent_type="main",
        custom_title="Shared 任务",
        workspace_path=str(repo),
        origin_session_id="root0001",
        origin_depth=1,
        project_id="proj-1",
        workspace_mode="shared",
    )
    wt_session.save()
    shared_session.save()
    manager.register_runtime_session(wt_session)
    manager.register_runtime_session(shared_session)

    # 1) 会话文件包含全部字段含 worktree
    raw_wt = json.loads((sessions_dir / "wt000001.json").read_text(encoding="utf-8"))
    assert raw_wt["origin_session_id"] == "root0001"
    assert raw_wt["origin_depth"] == 1
    assert raw_wt["project_id"] == "proj-1"
    assert raw_wt["workspace_mode"] == "worktree"
    assert raw_wt["worktree"]["branch"] == "df/demo-wt000001"

    # 2) get_summary() 不含 worktree，且仅 worktree 模式有 git_branch
    wt_sum = wt_session.get_summary()
    assert wt_sum["origin_session_id"] == "root0001"
    assert wt_sum["origin_depth"] == 1
    assert wt_sum["project_id"] == "proj-1"
    assert wt_sum["workspace_mode"] == "worktree"
    assert wt_sum["git_branch"] == "df/demo-wt000001"
    assert "worktree" not in wt_sum

    sh_sum = shared_session.get_summary()
    assert sh_sum["workspace_mode"] == "shared"
    assert sh_sum["git_branch"] is None
    assert "worktree" not in sh_sum

    # 3) /api/sessions 列表与 GET /api/sessions/{session_id} 详情都返回完整字段且不含 worktree
    client = _make_api_client(manager)
    list_resp = client.get("/api/sessions")
    assert list_resp.status_code == 200
    listed = {item["session_id"]: item for item in list_resp.json()["sessions"]}
    assert listed["wt000001"]["origin_session_id"] == "root0001"
    assert listed["wt000001"]["origin_depth"] == 1
    assert listed["wt000001"]["project_id"] == "proj-1"
    assert listed["wt000001"]["workspace_mode"] == "worktree"
    assert listed["wt000001"]["git_branch"] == "df/demo-wt000001"
    assert "worktree" not in listed["wt000001"]

    detail_resp = client.get("/api/sessions/wt000001")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["origin_session_id"] == "root0001"
    assert detail["origin_depth"] == 1
    assert detail["project_id"] == "proj-1"
    assert detail["workspace_mode"] == "worktree"
    assert detail["git_branch"] == "df/demo-wt000001"
    assert "worktree" not in detail

    # 4) 从磁盘重新加载 + 模拟索引回填未加载扩展字段的目录条目（model_fields_loaded=False）
    reloaded = AgentSession.load("wt000001")
    assert reloaded is not None
    assert reloaded.origin_session_id == "root0001"
    assert reloaded.origin_depth == 1
    assert reloaded.project_id == "proj-1"
    assert reloaded.workspace_mode == "worktree"
    assert reloaded.git_branch == "df/demo-wt000001"
    assert reloaded.worktree["repo_path"] == str(repo)

    manager2 = SessionManager()
    # 模拟仅从旧索引行构建的 catalog 条目（model_fields_loaded=False）
    manager2._session_catalog._entries["wt000001"] = SessionMetadata(
        session_id="wt000001",
        session_type="main",
        parent_id=None,
        status="running",
        task="",
        created_at=wt_session.created_at,
        updated_at=wt_session.updated_at,
        message_count=0,
        last_message="",
        agent_type="main",
        runtime_scope="interactive",
        persisted_status="running",
        model_fields_loaded=False,
    )
    refreshed = {item["session_id"]: item for item in manager2.get_main_session_summaries()}
    assert refreshed["wt000001"]["origin_session_id"] == "root0001"
    assert refreshed["wt000001"]["project_id"] == "proj-1"
    assert refreshed["wt000001"]["workspace_mode"] == "worktree"
    assert refreshed["wt000001"]["git_branch"] == "df/demo-wt000001"

    # 即使 worktree 目录被移走，git_branch 也能回退到记录里的分支名
    _git(repo, "worktree", "remove", "--force", str(wt_dir))
    assert reloaded.git_branch == "df/demo-wt000001"


def test_sidebar_new_main_session_persists_project_id(tmp_path, monkeypatch):
    sessions_dir = _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch)
    _configure_models(monkeypatch)
    monkeypatch.setattr("src.core.llm_client.create_llm", lambda **_kw: ScriptedModel(responses=[AIMessage(content="ok")]))
    monkeypatch.setattr("src.core.llm_client.create_startup_llm", lambda **_kw: ScriptedModel(responses=[AIMessage(content="ok")]))

    proj_dir = tmp_path / "my_project"
    proj_dir.mkdir()
    store = ProjectStore(tmp_path)
    proj = store.add(str(proj_dir), name="MyProject")
    monkeypatch.setattr("src.projects.store.get_project_store", lambda: store)

    manager = SessionManager()
    manager.set_builders(PromptBuilder(_make_prompt_manager(tmp_path)), ToolAssembler(manager, _make_registry(manager, tmp_path)))
    client = _make_api_client(manager)

    resp = client.post("/api/sessions/main/new", json={"agent_type": "main", "project_id": proj.id})
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    sid = body["session_id"]

    raw = json.loads((sessions_dir / f"{sid}.json").read_text(encoding="utf-8"))
    assert raw["project_id"] == proj.id
    detail = client.get(f"/api/sessions/{sid}").json()
    assert detail["project_id"] == proj.id


# ============================================================
# 2. start_session：上下文隔离、校验、回滚、上限、桥接与提示
# ============================================================


def test_start_session_creates_sidebar_session_auto_starts_with_isolated_context(tmp_path, monkeypatch):
    sessions_dir = _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch)
    _configure_models(monkeypatch)

    child_done = asyncio.Event()
    child_model = ScriptedModel(responses=[AIMessage(content="首轮已完成，结果在这里")])
    orig_generate = child_model._astream

    async def tracked_astream(*args, **kwargs):
        async for chunk in orig_generate(*args, **kwargs):
            yield chunk
        child_done.set()

    child_model._astream = tracked_astream
    parent_model = ScriptedModel(responses=[AIMessage(content="收到回报")])
    created_models = [parent_model, child_model]

    def fake_create_llm(**_kw):
        return created_models.pop(0) if created_models else ScriptedModel(responses=[AIMessage(content="ok")])

    monkeypatch.setattr("src.core.llm_client.create_llm", fake_create_llm)
    monkeypatch.setattr("src.core.llm_client.create_startup_llm", fake_create_llm)

    emitted: list[dict] = []
    monkeypatch.setattr("src.agent.session_manager._try_emit_event", emitted.append)

    manager = SessionManager()
    manager._workspace_manager = WorkspaceManager(tmp_path / "workspaces")
    registry = _make_registry(manager, tmp_path)
    manager.set_builders(PromptBuilder(_make_prompt_manager(tmp_path)), ToolAssembler(manager, registry))

    # 工具组与 CLI 桥接检查（方案 3.5 / 3.9）
    assert registry.get_tool_group_id("start_session") == "session_main"
    assert registry.get_tool_group_id("stop_session") == "session_main"
    assert "start_session" not in NOT_BRIDGED_TOOLS
    assert "stop_session" not in NOT_BRIDGED_TOOLS
    bridged_names = {t.name for t in bridged_tools(create_session_tools(manager), registry)}
    assert {"start_session", "stop_session"}.issubset(bridged_names)

    # 工具参数与说明检查：prompt 必须自足，模型列表不写进说明
    tools_by_name = {t.name: t for t in create_session_tools(manager)}
    start_tool = tools_by_name["start_session"]
    prompt_field_desc = start_tool.args_schema.model_fields["prompt"].description
    assert "必须自足" in prompt_field_desc
    assert "glm:glm-5" not in start_tool.description
    assert "glm:glm-5" not in start_tool.args_schema.model_fields["model"].description
    assert "worktree" in start_tool.description

    # 主提示配置检查（方案 3.9）
    prompts_raw = json.loads(
        (Path(__file__).resolve().parents[1] / "config" / "prompts_config.json").read_text(encoding="utf-8")
    )
    main_sections = {s["name"]: s["content"] for s in prompts_raw["agents"]["main"]["sections"]}
    combined_delegation = main_sections["multi_agent"] + "\n" + main_sections["sub_agent_strategy"]
    assert "start_session" in combined_delegation
    assert "worktree" in combined_delegation
    assert "不要轮询" in combined_delegation or "不轮询" in combined_delegation

    async def scenario():
        try:
            main_res = await manager.create_main_session(agent_type="main")
            caller_id = main_res["session_id"]
            caller = manager.get_session(caller_id)

            # 子会话硬门禁拒绝 start_session 与 stop_session
            sub_caller = AgentSession(session_id="sub-deny", session_type="sub", parent_id=caller_id)
            manager.register_runtime_session(sub_caller)
            set_session_context(session=sub_caller, session_id=sub_caller.session_id, session_type="sub")
            try:
                for tool_name, payload in (
                    ("start_session", {"title": "t", "prompt": "p"}),
                    ("stop_session", {"session_id": "x"}),
                ):
                    denied = json.loads(await tools_by_name[tool_name].ainvoke(payload))
                    assert denied["success"] is False
                    assert denied["code"] == "sub_session_forbidden"
            finally:
                set_session_context()

            # 主会话调用 start_session
            set_session_context(session=caller, session_id=caller_id, session_type="main")
            try:
                raw_res = await start_tool.ainvoke(
                    {"title": "独立重构", "prompt": "完整背景：执行独立重构任务"}
                )
            finally:
                set_session_context()

            res = json.loads(raw_res)
            assert res["success"] is True
            new_id = res["session_id"]
            assert res["title"] == "独立重构"
            assert res["workspace_mode"] == "shared"
            assert res["workspace_path"]
            assert "git_branch" not in res

            # session_update 事件发出，侧栏可立刻看到
            assert any(
                evt.get("type") == "session_update"
                and evt.get("action") == "created"
                and evt.get("session_id") == new_id
                for evt in emitted
            )

            # 等待首轮自动完成
            await asyncio.wait_for(child_done.wait(), timeout=2.0)
            # 上下文隔离：子会话首轮运行时看到的 session_id 是新会话自己，不是 caller
            assert child_model.observed_ctx_session_ids == [new_id]

            new_session = manager.get_session(new_id)
            assert new_session.origin_session_id == caller_id
            assert new_session.origin_depth == 1
            assert new_session.workspace_mode == "shared"
            # 首轮记录带有会话间来源标记
            user_msgs = [m for m in new_session.record if m.get("type") == "user"]
            assert user_msgs and user_msgs[0].get("source") == f"agent:{caller_id}"
            assert caller_id in user_msgs[0]["content"]
            # 已持久化到文件
            saved = json.loads((sessions_dir / f"{new_id}.json").read_text(encoding="utf-8"))
            assert saved["origin_session_id"] == caller_id
            assert saved["origin_depth"] == 1
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_start_session_validates_agent_model_effort_and_rolls_back_worktree(tmp_path, monkeypatch):
    sessions_dir = _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch)
    _configure_models(monkeypatch)
    monkeypatch.setattr("src.core.llm_client.create_llm", lambda **_kw: ScriptedModel(responses=[AIMessage(content="ok")]))
    monkeypatch.setattr("src.core.llm_client.create_startup_llm", lambda **_kw: ScriptedModel(responses=[AIMessage(content="ok")]))

    repo = tmp_path / "repo"
    _init_git_repo(repo)
    manager = SessionManager()
    manager._workspace_manager = WorkspaceManager(tmp_path / "workspaces")
    manager.set_builders(PromptBuilder(_make_prompt_manager(tmp_path)), ToolAssembler(manager, _make_registry(manager, tmp_path)))

    async def scenario():
        try:
            caller_res = await manager.create_main_session(agent_type="main", workspace_path=str(repo))
            caller_id = caller_res["session_id"]

            # 未知智能体
            bad_agent = await manager.start_session(
                caller_session_id=caller_id, title="t", prompt="p", agent_type="no_such_agent"
            )
            assert bad_agent["success"] is False
            assert bad_agent["code"] == "unknown_agent_type"

            # 不可用模型 -> 列出当前可用模型
            bad_model = await manager.start_session(
                caller_session_id=caller_id, title="t", prompt="p", model="missing:m1"
            )
            assert bad_model["success"] is False
            assert "glm:glm-5" in bad_model["message"]

            # 不合法思考档位 -> 列出该模型可选档位
            bad_effort = await manager.start_session(
                caller_session_id=caller_id, title="t", prompt="p", model="glm:glm-5", reasoning_effort="ultra"
            )
            assert bad_effort["success"] is False
            assert "high" in bad_effort["message"]

            # 首轮 route_message 失败时回滚已建好的 worktree 与会话
            monkeypatch.setattr(
                manager,
                "route_message",
                AsyncMock(return_value={"success": False, "code": "boom", "message": "模拟首轮投递失败"}),
            )
            failed = await manager.start_session(
                caller_session_id=caller_id,
                title="回滚测试",
                prompt="做点事",
                workspace="worktree",
                branch_hint="rollback-case",
            )
            assert failed["success"] is False
            assert "模拟首轮投递失败" in failed["message"]

            # 确认 worktree 目录、记录、分支与新会话均已回收
            wt_root = tmp_path / "worktrees"
            assert not wt_root.exists() or list(wt_root.iterdir()) == []
            assert set(manager.sessions.keys()) == {caller_id}
            branches = _git(repo, "branch", "--list", "df/rollback-case-*")
            assert branches == ""
            assert [p.stem for p in sessions_dir.glob("*.json") if p.stem != caller_id] == []
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_start_session_depth_and_concurrency_limits(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch)
    _configure_models(monkeypatch)
    monkeypatch.setattr("src.core.llm_client.create_llm", lambda **_kw: ScriptedModel(responses=[AIMessage(content="ok")]))
    monkeypatch.setattr("src.core.llm_client.create_startup_llm", lambda **_kw: ScriptedModel(responses=[AIMessage(content="ok")]))
    monkeypatch.setattr(AgentSession, "start_consumer", lambda _self, **_kw: None)

    manager = SessionManager()
    manager.set_builders(PromptBuilder(_make_prompt_manager(tmp_path)), ToolAssembler(manager, _make_registry(manager, tmp_path)))

    async def scenario():
        try:
            assert config.START_SESSION_MAX_DEPTH == 2
            assert config.START_SESSION_MAX_CONCURRENT_CHILDREN == 3

            root = (await manager.create_main_session(agent_type="main"))["session_id"]
            assert manager.get_session(root).origin_depth == 0

            # 层级 0 -> 1 -> 2 允许；2 -> 3 拒绝
            d1 = await manager.start_session(caller_session_id=root, title="D1", prompt="p1")
            assert d1["success"] is True
            d1_sess = manager.get_session(d1["session_id"])
            assert d1_sess.origin_depth == 1
            d1_sess.clear_pending_inbox()

            d2 = await manager.start_session(caller_session_id=d1["session_id"], title="D2", prompt="p2")
            assert d2["success"] is True
            d2_sess = manager.get_session(d2["session_id"])
            assert d2_sess.origin_depth == 2
            d2_sess.clear_pending_inbox()

            d3 = await manager.start_session(caller_session_id=d2["session_id"], title="D3", prompt="p3")
            assert d3["success"] is False
            assert d3["code"] == "origin_depth_exceeded"
            assert "上限" in d3["message"]

            # 并发上限按“正在执行”（运行中或队列非空），不看 status
            # 此时 d1 队列已空、未运行，即使 status == "running" 也不计入并发上限
            assert d1_sess.status == "running"
            # 连续发起 3 个带待消费消息的会话（队列非空即正在执行），第 4 个拒绝
            started_ids = []
            for idx in range(3):
                r = await manager.start_session(caller_session_id=root, title=f"C{idx}", prompt=f"p{idx}")
                assert r["success"] is True
                started_ids.append(r["session_id"])

            over = await manager.start_session(caller_session_id=root, title="C3", prompt="p3")
            assert over["success"] is False
            assert over["code"] == "origin_concurrency_exceeded"
            assert "上限" in over["message"]

            # 清空其中一个的队列后，立即允许再发起
            manager.get_session(started_ids[0]).clear_pending_inbox()
            again = await manager.start_session(caller_session_id=root, title="C4", prompt="p4")
            assert again["success"] is True
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


# ============================================================
# 3. 被发起会话的通知（方案 3.3）
# ============================================================


def test_originated_session_notifications_native_rules_and_no_chain(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch)
    _configure_models(monkeypatch)

    manager = SessionManager()
    routed: list[tuple[str, str, str]] = []
    orig_route = manager.route_message

    routed_kinds: list[str] = []

    async def spy_route(
        from_session_id: str, to_session_id: str, content: str, *, kind: str = "message", delivery: str = "auto",
    ):
        del delivery
        routed.append((from_session_id, to_session_id, content))
        routed_kinds.append(kind)
        return {"success": True, "message": "ok"}

    monkeypatch.setattr(manager, "route_message", spy_route)

    async def scenario():
        try:
            session_a = _make_session(session_id="sess-A", session_type="main", custom_title="A")
            session_b = _make_session(
                session_id="sess-B",
                session_type="main",
                custom_title="后端重构",
                origin_session_id="sess-A",
                origin_depth=1,
            )
            session_c = _make_session(
                session_id="sess-C",
                session_type="main",
                custom_title="单测补齐",
                origin_session_id="sess-B",
                origin_depth=2,
            )
            for s in (session_a, session_b, session_c):
                manager.register_runtime_session(s)

            # 发起方触发的轮次只通知直接发起方一次。不超过 4,000 字的正文全文转交，不带手写前缀。
            long_reply = "结" * 450
            session_b.setup_graph(
                llm=ScriptedModel(responses=[AIMessage(content=long_reply)]),
                tools=create_session_tools(manager),
            )
            await session_b.send_message("开始吧", source="agent:sess-A")
            assert len(routed) == 1
            frm, to, body = routed[0]
            assert frm == "sess-B" and to == "sess-A"
            assert body == long_reply
            assert routed_kinds == ["turn_end"]

            # 2) 用户在侧栏直接对话（source="human"）-> 不通知发起方
            routed.clear()
            session_b.setup_graph(
                llm=ScriptedModel(responses=[AIMessage(content="侧栏直接回复")]),
                tools=create_session_tools(manager),
            )
            await session_b.send_message("用户手敲的问题", source="human")
            assert routed == []

            # 3) 本轮已通过 send_message 向发起方回报过 -> 不再发兜底通知
            routed.clear()
            session_b.setup_graph(
                llm=ScriptedModel(
                    responses=[
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": "call_sm_1",
                                    "name": "send_message",
                                    "args": {"session_id": "sess-A", "content": "显式汇报完成"},
                                }
                            ],
                        ),
                        AIMessage(content="最终总结文字"),
                    ]
                ),
                tools=create_session_tools(manager),
            )
            await session_b.send_message("再跑一轮", source="agent:sess-A")
            assert len(routed) == 1
            assert routed[0] == ("sess-B", "sess-A", "显式汇报完成")

            # 4) A -> B -> C：C 触发 B 的轮次（source="agent:sess-C"）不沿来源链再通知 A
            routed.clear()
            session_b.setup_graph(
                llm=ScriptedModel(responses=[AIMessage(content="B 处理了 C 的汇报")]),
                tools=create_session_tools(manager),
            )
            await session_b.send_message("C 汇报给你", source="agent:sess-C")
            assert routed == []
            assert orig_route is not None
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_originated_session_notifications_cli_and_cold_or_deleted_origin(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch)
    _configure_models(monkeypatch)
    monkeypatch.setattr("src.core.llm_client.create_llm", lambda **_kw: ScriptedModel(responses=[AIMessage(content="冷会话已激活")]))

    manager = SessionManager()
    routed: list[tuple[str, str, str]] = []

    async def scenario():
        try:
            origin = _make_session(session_id="orig-1", session_type="main", custom_title="发起方")
            origin.save()
            # 先把 origin 设为已删除之外的冷主会话（仅在 catalog，不在热内存）
            manager._session_catalog.upsert_session(origin)

            cli_child = _make_session(
                session_id="cli-child",
                session_type="main",
                custom_title="CLI 任务",
                origin_session_id="orig-1",
                origin_depth=1,
                runtime_kind="cli_claude",
            )
            manager.register_runtime_session(cli_child)

            adapter = FakeCliAdapter(run_fn=lambda _a, _c: asyncio.sleep(0, result="CLI 完成 " + ("X" * 420)))
            host = SessionHost(
                cli_child,
                append_prompt="",
                workspace_path=str(tmp_path),
                session_manager=manager,
                interruptible=True,
            )
            host.check_available = lambda: None
            host.check_provider = lambda: None
            cli_child.attach_delegate_runtime(adapter, host=host, tools=[], kind="cli_claude")

            # 1) CLI 发起方触发轮次 -> 通知冷的交互主会话 orig-1，先激活再入队
            activated_ids: list[str] = []
            orig_activate = manager.activate_main_session

            async def spy_activate(sid: str):
                activated_ids.append(sid)
                s = AgentSession.load(sid)
                s.setup_graph(llm=ScriptedModel(responses=[AIMessage(content="ok")]), tools=[])
                manager.register_main(s)
                return True

            monkeypatch.setattr(manager, "activate_main_session", spy_activate)
            await host.run_turn("请执行", source="agent:orig-1", source_name="agent_orig-1", attachments=None)
            assert activated_ids == ["orig-1"]
            assert not manager.get_session("orig-1").inbox.empty()
            queued_msg = manager.get_session("orig-1").inbox.get_nowait()
            manager.get_session("orig-1").inbox.task_done()
            assert "cli-child" in queued_msg.content
            assert ("X" * 420) in queued_msg.content
            assert "已截断" not in queued_msg.content

            # 2) CLI 本轮已向发起方 send_message -> 不重复通知
            orig_route_fn = manager.route_message
            monkeypatch.setattr(manager, "route_message", AsyncMock(side_effect=lambda **kw: routed.append((kw["from_session_id"], kw["to_session_id"], kw["content"])) or {"success": True}))
            async def run_with_send(_a, _c):
                cli_child.delegate_bridge_send_targets.add("orig-1")
                return "完成总结"

            adapter._run_fn = run_with_send
            await host.run_turn("第二轮", source="agent:orig-1", source_name="agent_orig-1", attachments=None)
            assert routed == []

            # 3) CLI 侧栏用户直接对话 -> 不通知
            adapter._run_fn = lambda _a, _c: asyncio.sleep(0, result="用户对话回复")
            await host.run_turn("侧栏提问", source="human", source_name="", attachments=None)
            assert routed == []

            # 4) 发起方已删除 -> route_message 丢弃并记日志，不抛错
            monkeypatch.setattr(manager, "activate_main_session", orig_activate)
            monkeypatch.setattr(manager, "route_message", orig_route_fn)
            manager.sessions.pop("orig-1", None)
            manager._session_catalog.remove("orig-1")
            (tmp_path / "sessions" / "orig-1.json").unlink(missing_ok=True)
            dropped = await manager.route_message("cli-child", "orig-1", "通知内容")
            assert dropped["success"] is False
        finally:
            await manager.shutdown()

    asyncio.run(scenario())

