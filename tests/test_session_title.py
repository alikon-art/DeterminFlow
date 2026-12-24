"""Names of conversations: which one a list shows, the CLI's own, and the one a model call makes."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessageChunk

import src.agent.session_title as titles
from src.agent.session import AgentSession
from src.agent.session_catalog import SessionMetadata, display_title
from src.session_index.models import session_projection
from src.session_runtime.host import SessionHost
from tests.test_session_history_web import anyio_backend, client, history_web  # noqa: F401

pytestmark = pytest.mark.anyio


def user(text, **extra):
    return {"id": "msg_00001", "type": "user", "content": text, **extra}


async def settled():
    await asyncio.gather(*titles._tasks)


@pytest.fixture
def named(history_web, monkeypatch):
    """A chat nobody has named, and a naming model that answers from a script."""
    asked, answers = [], []

    async def ask(model, text):
        asked.append((model, text))
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(titles, "_ask_model", ask)

    def add(sid="chat", *, title="", record=(), **fields):
        session = history_web.add(sid, title=title, graph=True)
        session.record, session._msg_counter = list(record), len(record)
        session._restore_lc_from_record()
        for name, value in fields.items():
            setattr(session, name, value)
        return session

    return SimpleNamespace(env=history_web, add=add, asked=asked, answers=answers)


# ---- which name is shown -----------------------------------------------------

def test_the_first_available_name_wins():
    record = [{"type": "system_prompt", "content": "x"}, user("帮我看看\n  登录流程")]
    assert display_title("我的标题", "自动名称", "任务", record) == "我的标题"
    assert display_title(None, "自动名称", "任务", record) == "自动名称"
    assert display_title(None, None, "任务", record) == "任务"
    assert display_title(None, None, "", record) == "帮我看看 登录流程"
    assert display_title(None, None, "", []) == display_title(None, None, "", None) == ""


def test_the_first_message_shows_references_by_name_and_is_cut():
    message = user("看 /work/demo/src/app.py 和 @agent:reviewer#a1 的意见", attachments=[
        {"name": "app.py", "absolute_path": "/work/demo/src/app.py"},
        {"name": "审查员", "resource_type": "agent", "resource_id": "a1", "reference_text": "@agent:reviewer#a1"},
    ])
    assert display_title(None, None, "", [message]) == "看 app.py 和 @审查员 的意见"
    assert display_title(None, None, "", [user("长" * 80)]) == "长" * 60 + "…"


def test_saved_names_reach_the_list_and_the_index():
    session = AgentSession(session_id="chat", session_type="main", runtime_scope="interactive")
    session.record = [user("你好")]
    assert "auto_title" not in session.to_dict()
    session.auto_title = "登录改版"
    data = json.loads(json.dumps(session.to_dict()))
    assert AgentSession.from_dict(data).display_title == "登录改版"
    assert SessionMetadata.from_data(data).task == "登录改版"
    assert session_projection(data, source_path="chat.json", source_revision=1)["title"] == "登录改版"
    del data["auto_title"]
    assert SessionMetadata.from_data(data).task == "你好"
    assert session_projection(data, source_path="chat.json", source_revision=1)["title"] == "你好"


@pytest.mark.parametrize("raw,title", [
    ("  “重构登录流程”\n多余的一行", "重构登录流程"),
    ('"Fix  login"', "Fix login"),
    ("修复 `login` 命令", "修复 `login` 命令"),
    ("长" * 120, "长" * 99 + "…"),
    ("\n  ", ""),
    (None, ""),
])
def test_names_become_one_clean_line(raw, title):
    assert titles.clean_title(raw) == title


# ---- names from a CLI --------------------------------------------------------

async def test_a_cli_name_is_kept_shown_and_announced_without_counting_as_activity(history_web, monkeypatch, tmp_path):
    from src import config

    monkeypatch.setattr(config, "CLI_SESSIONS_DIR", tmp_path / "cli")
    events = []
    monkeypatch.setattr("src.agent.session_lifecycle._try_emit_event", events.append)
    session = history_web.add("cli", title="")
    before = session.updated_at
    host = SessionHost(session, append_prompt="", workspace_path="/work/demo", session_manager=history_web.manager)

    await host.report_title("Why Binary Search Requires Sorted Arrays")
    await host.report_title("Why Binary Search Requires Sorted Arrays")
    await host.report_title("  ")

    assert events == [{"type": "session_update", "action": "updated", "session_id": "cli"}]
    assert history_web.manager._session_catalog.get("cli").task == session.display_title == session.auto_title
    assert session.auto_title == "Why Binary Search Requires Sorted Arrays" and session.updated_at == before
    session.custom_title = "二分查找"
    await host.report_title("Binary Search")
    assert (session.display_title, session.auto_title) == ("二分查找", "Binary Search")


async def test_a_sub_session_keeps_its_task_as_its_name(history_web, monkeypatch, tmp_path):
    from src import config

    monkeypatch.setattr(config, "CLI_SESSIONS_DIR", tmp_path / "cli")
    session = history_web.add("helper", title="检查登录", session_type="sub")
    host = SessionHost(session, append_prompt="", workspace_path="/work/demo", session_manager=history_web.manager)
    await host.report_title("Check login")
    assert session.display_title == "检查登录"


# ---- names for model API conversations ---------------------------------------

async def test_the_first_message_names_the_chat_beside_its_turn(named):
    session = named.add(model_id="test:model")
    named.answers.append("“登录流程改版”")
    await session.send_message("帮我重构登录流程")
    await settled()
    assert named.asked == [("test:model", "帮我重构登录流程")]
    async with client(named.env.app) as http:
        listed = (await http.get("/api/sessions")).json()["sessions"]
        assert [item["task"] for item in listed if item["session_id"] == "chat"] == ["登录流程改版"]
        assert (await http.get("/api/sessions/chat")).json()["task"] == "登录流程改版"
    # The next message does not name it again.
    await session.send_message("再看看注册")
    await settled()
    assert len(named.asked) == 1


async def test_a_greeting_or_a_failed_call_leaves_the_name_to_the_next_messages(named):
    session = named.add()
    named.answers += ["NONE", RuntimeError("offline"), "登录流程改版"]
    for text in ("你好", "在吗"):
        await session.send_message(text)
        await settled()
        assert session.auto_title is None and session.display_title == "你好"
    named.env.model.responses *= 2
    await session.send_message("帮我重构登录流程")
    await settled()
    assert session.display_title == "登录流程改版"
    assert named.asked[-1][1] == "你好\n在吗\n帮我重构登录流程"


async def test_naming_stops_after_the_first_messages(named):
    session = named.add(record=[user(text) for text in ("一", "二", "三")])
    await session.send_message("四")
    assert not titles._tasks and not named.asked and session.display_title == "一"


@pytest.mark.parametrize("fields", [
    {"custom_title": "我起的"}, {"title": "源会话（分叉）"}, {"resource_owner": "bishu-novel"},
])
async def test_chats_that_already_have_a_name_or_an_owner_are_left_alone(named, fields):
    session = named.add(**fields)
    await session.send_message("帮我重构登录流程")
    assert not titles._tasks and not named.asked


async def test_messages_from_other_sessions_do_not_name_a_chat(named):
    session = named.add()
    await session.send_message("[来自 会话 A 的消息]\n\n你好", source="agent")
    assert not titles._tasks and not named.asked


async def test_a_user_title_given_meanwhile_stays_and_a_deleted_chat_stays_deleted(named, monkeypatch):
    session = named.add()
    release = asyncio.Event()

    async def ask(_model, _text):
        await release.wait()
        return "登录流程改版"

    monkeypatch.setattr(titles, "_ask_model", ask)
    await session.send_message("帮我重构登录流程")
    session.custom_title = "我起的"
    other = named.add("gone")
    named.env.model.responses *= 2
    await other.send_message("帮我重构登录流程")
    named.env.manager.forget_removed_sessions(["gone"])
    (named.env.disk / "gone.json").unlink(missing_ok=True)
    release.set()
    await settled()
    assert (session.display_title, session.auto_title) == ("我起的", "登录流程改版")
    assert other.auto_title is None and named.env.manager._session_catalog.get("gone") is None


async def test_the_naming_call_is_one_plain_request(monkeypatch):
    seen = {}

    class Model:
        async def astream(self, messages):
            seen["messages"] = [message.content for message in messages]
            for part in ("登录", [{"type": "text", "text": "流程改版"}]):
                yield AIMessageChunk(content=part)

    monkeypatch.setattr("src.core.llm_client.create_llm", lambda **options: seen.update(options) or Model())
    monkeypatch.setattr("src.core.llm_client._resolve_model_override", lambda model, _manager: model)
    monkeypatch.setattr("src.core.model_probe._probe_model_params", lambda _model: {"thinking_enabled": False})
    assert await titles._ask_model("test:model", "帮我重构登录流程") == "登录流程改版"
    assert seen["messages"] == [titles.PROMPT, "帮我重构登录流程"]
    assert (seen["model_override"], seen["model_params"], seen["provider_retries_enabled"]) == (
        "test:model", {"thinking_enabled": False}, False)
