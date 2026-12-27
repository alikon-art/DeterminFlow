"""长结果按 4,000 字截断，complete_task 解析产出路径，route_message 接收类型参数。"""
from __future__ import annotations

import asyncio
import json

from langchain_core.messages import AIMessage

from src.agent.session import AgentSession
from src.agent.session_handoff import HANDOFF_MAX_CHARS, clip_handoff_text
from src.agent.session_manager import SessionManager
from src.session.context import set_session_context
from src.tools.communication_tools import create_complete_task_tool
from tests._agent_tools_sub_layer_support import _isolate_storage
from tests.test_agent_tools_session_layer import ScriptedModel


def _capture(manager: SessionManager):
    routed: list[dict] = []

    async def route(**kwargs):
        routed.append(kwargs)
        return {"success": True, "message": "ok"}

    manager.route_message = route
    return routed


def test_clip_keeps_3000_chars_and_suffixes_5000_chars():
    short = "文" * 3000
    assert clip_handoff_text(short, session_id="sender", recipient_is_sub=False) == short
    long_text = "文" * 5000
    parent_copy = clip_handoff_text(long_text, session_id="sender", recipient_is_sub=False)
    assert parent_copy[:HANDOFF_MAX_CHARS] == "文" * HANDOFF_MAX_CHARS
    assert parent_copy.endswith(
        "（已截断：全文 5000 字，用 get_session(session_id=\"sender\") 读取；超过 2 万字的部分用 get_session_messages）"
    )
    child_copy = clip_handoff_text(long_text, session_id="sender", recipient_is_sub=True)
    assert child_copy == ("文" * HANDOFF_MAX_CHARS) + "（已截断：全文 5000 字）"
    assert "get_session" not in child_copy


def test_native_handoff_uses_kind_and_clips_at_4000(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    manager = SessionManager()
    routed = _capture(manager)
    parent = AgentSession(session_id="parent-main", session_type="main")
    nested = AgentSession(session_id="parent-sub", session_type="sub", parent_id="parent-main")
    manager.register_runtime_session(parent)
    manager.register_runtime_session(nested)
    child = AgentSession(session_id="child-1", session_type="sub", parent_id=parent.session_id)
    grandchild = AgentSession(session_id="child-2", session_type="sub", parent_id=nested.session_id)
    manager.register_runtime_session(child)
    manager.register_runtime_session(grandchild)

    async def scenario():
        await child._route_unreported_native_text("文" * 3000, reported_to_parent=False, source="human")
        await child._route_unreported_native_text("文" * 5000, reported_to_parent=False, source="human")
        await grandchild._route_unreported_native_text("字" * 5000, reported_to_parent=False, source="human")

    asyncio.run(scenario())
    assert routed[0]["kind"] == "turn_end"
    assert routed[0]["content"] == "文" * 3000
    assert "delivery" not in routed[0]
    assert "[子Agent 本轮结束]" not in routed[1]["content"]
    assert routed[1]["content"].startswith("文" * 4000)
    assert f'get_session(session_id="{child.session_id}")' in routed[1]["content"]
    assert routed[2]["content"].endswith("（已截断：全文 5000 字）")
    assert "get_session" not in routed[2]["content"]


def test_complete_task_reports_absolute_artifact_without_rejecting_missing_file(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    manager = SessionManager()
    routed = _capture(manager)
    parent = AgentSession(session_id="parent-task", session_type="main")
    child = AgentSession(
        session_id="child-task", session_type="sub", parent_id=parent.session_id, workspace_path=str(tmp_path),
    )
    manager.register_runtime_session(parent)
    manager.register_runtime_session(child)
    (tmp_path / "note.txt").write_text("产出", encoding="utf-8")
    tool = create_complete_task_tool(manager)

    async def scenario():
        set_session_context(session_id=child.session_id, parent_id=parent.session_id, workspace_path=str(tmp_path))
        try:
            existing = json.loads(await tool.ainvoke({"summary": "写好了", "artifact_path": "note.txt"}))
            missing = json.loads(await tool.ainvoke({"summary": "路径空", "artifact_path": "missing.txt"}))
            long_result = json.loads(await tool.ainvoke({"summary": "结" * 5000}))
            short_parent = AgentSession(session_id="nested-parent", session_type="sub")
            manager.register_runtime_session(short_parent)
            set_session_context(session_id=child.session_id, parent_id=short_parent.session_id)
            nested = json.loads(await tool.ainvoke({"summary": "结" * 5000}))
            return existing, missing, long_result, nested
        finally:
            set_session_context()

    existing, missing, long_result, nested = asyncio.run(scenario())
    assert existing["success"] is True
    assert missing["success"] is True
    assert long_result["success"] is True
    assert nested["success"] is True
    note_path = (tmp_path / "note.txt").resolve()
    assert routed[0]["kind"] == "report"
    assert routed[0]["content"] == f"写好了\n完整产出: {note_path}"
    assert "文件不存在" not in routed[0]["content"]
    assert routed[1]["content"] == f"路径空\n完整产出: {(tmp_path / 'missing.txt').resolve()}（文件不存在）"
    assert routed[2]["content"].startswith("结" * 4000)
    assert f'get_session(session_id="{child.session_id}")' in routed[2]["content"]
    assert routed[3]["content"].endswith("（已截断：全文 5000 字）")
    assert "[子Agent 完成]" not in routed[0]["content"]


def test_route_message_accepts_kind_and_still_queues_unprefixed_body(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    manager = SessionManager()
    parent = AgentSession(session_id="parent-route", session_type="main")
    child = AgentSession(session_id="child-route", session_type="sub", parent_id=parent.session_id)
    manager.register_runtime_session(parent)
    manager.register_runtime_session(child)
    parent.setup_graph(llm=ScriptedModel(responses=[AIMessage(content="ok")]), tools=[])
    child.setup_graph(llm=ScriptedModel(responses=[AIMessage(content="ok")]), tools=[])

    async def scenario():
        try:
            result = await manager.route_message(
                child.session_id, parent.session_id, "纯正文", kind="report", delivery="queue",
            )
            assert result["success"] is True
            queued = parent.inbox.get_nowait()
            parent.inbox.task_done()
            assert queued.content.endswith("纯正文")
            assert "[子Agent 完成]" not in queued.content
            assert "纯正文" in queued.content
        finally:
            await manager.shutdown()

    asyncio.run(scenario())
