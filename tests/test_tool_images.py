"""Plugin tools return images: stored per session, referenced in history, sent only to the model."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from PIL import Image

import src.config as config
from src.core.image_delivery import hydrate_images_for_request, request_contains_image_bytes
from src.core.tool_images import parse_tool_image_ref, read_tool_image
from src.extension_api import TOOLS_IMAGES, tool_image_result
from src.session.context import set_session_context
from src.session_runtime.host import SessionHost
from tests.session_runtime_fixture import fixture_registry

SUPERSEDED = "已被更新的截图取代"


@pytest.fixture(autouse=True)
def images_root(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    model = {"maxContextTokens": 200000}
    monkeypatch.setattr("src.core.model_manager.get_model_manager",
                        lambda: SimpleNamespace(get_model_info=lambda _model=None: model, model=model))
    yield tmp_path / "data" / "tool-images"
    set_session_context()


def picture(kind="JPEG", size=(40, 30), seed=0, noise=False) -> bytes:
    rng = random.Random(seed)
    if noise:
        image = Image.frombytes("RGB", size, rng.randbytes(size[0] * size[1] * 3))
    else:
        image = Image.new("RGB", size, (seed % 256, seed // 256, 90))
    output = BytesIO()
    image.save(output, format=kind)
    return output.getvalue()


async def capture(image, *, session_id="s1", text="", **context):
    set_session_context(session_id=session_id, model_id="demo:model", **context)
    return await tool_image_result(image, text=text)


def turn(results: list[dict], *, name="browser_screenshot") -> list:
    messages = [HumanMessage("看看页面")]
    for index, result in enumerate(results):
        messages += [
            AIMessage("", tool_calls=[{"id": f"c{index}", "name": name, "args": {}}]),
            ToolMessage(json.dumps(result, ensure_ascii=False), tool_call_id=f"c{index}", name=name),
        ]
    return messages


def sent_images(messages: list) -> list[bytes]:
    return [
        base64.b64decode(block["image_url"]["url"].split(",", 1)[1])
        for message in messages if isinstance(message, HumanMessage) and isinstance(message.content, list)
        for block in message.content if block["type"] == "image_url"
    ]


def tool_payloads(messages: list) -> list[dict]:
    return [json.loads(message.content) for message in messages if isinstance(message, ToolMessage)]


async def hydrate(messages, *, session_id="s1"):
    set_session_context(session_id=session_id)
    before = [message.model_dump() for message in messages]
    result = await hydrate_images_for_request(messages, model_override="demo:model")
    assert [message.model_dump() for message in messages] == before
    assert not request_contains_image_bytes(messages)
    return result


def test_result_holds_a_reference_and_the_session_directory_holds_the_bytes(images_root):
    async def scenario():
        image = picture()
        result = await capture(image, text="标题 data:image/png;base64,AAAA 结束")
        ref = parse_tool_image_ref(result)
        assert result["data"]["text"] == "标题 data:image/png;（内嵌数据已省略） 结束"
        assert set(ref) == {"sha256", "content_type", "width", "height", "size"}
        assert (ref["content_type"], ref["width"], ref["height"], ref["size"]) == ("image/jpeg", 40, 30, len(image))
        assert parse_tool_image_ref(json.dumps(result)) == ref
        stored = images_root / "s1" / ref["sha256"]
        assert stored.read_bytes() == image == read_tool_image("s1", ref["sha256"]).content
        if os.name != "nt":
            assert stored.stat().st_mode & 0o777 == 0o600
            assert stored.parent.stat().st_mode & 0o777 == 0o700

        extra_field = json.loads(json.dumps(result))
        extra_field["data"]["tool_image_ref"]["path"] = "/etc/passwd"
        for forged in (extra_field, {**result, "note": ""}, {**result, "data": {**result["data"], "more": 1}},
                       {**result, "data": {"tool_image_ref": ref}}, "not json", None, [result]):
            assert parse_tool_image_ref(forged) is None
        assert read_tool_image("s2", ref["sha256"]) is None
        assert read_tool_image("s1", "../s1/" + ref["sha256"]) is None
        stored.write_bytes(b"damaged")
        assert read_tool_image("s1", ref["sha256"]) is None

    asyncio.run(scenario())


def test_result_text_is_cut_so_the_event_copy_still_parses(images_root):
    async def scenario():
        for text in ('"\\\n\x00' * 2000, "长" * 5000):
            content = json.dumps(await capture(picture(size=(8192, 2000)), text=text), ensure_ascii=False)
            assert len(content) < 2000 and parse_tool_image_ref(content[:2000]) is not None
            assert text.startswith(json.loads(content)["data"]["text"].removesuffix("…"))
        assert (await capture(picture(), text="长" * 1500))["data"]["text"] == "长" * 1500

    asyncio.run(scenario())


def test_the_session_image_route_serves_only_that_sessions_images(images_root, monkeypatch, tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.agent.checkpoint_branches import branch_error
    from src.agent.session import AgentSession
    from src.web.api_routes import router

    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    sessions = {name: AgentSession(session_id=name, session_type="main", agent_type="main") for name in ("s1", "s2")}
    app = FastAPI()
    app.include_router(router)
    app.state.session_manager = SimpleNamespace(get_session=sessions.get, sessions=sessions)
    own = parse_tool_image_ref(asyncio.run(capture(picture())))["sha256"]
    foreign = parse_tool_image_ref(asyncio.run(capture(picture(seed=9), session_id="s2")))["sha256"]

    with TestClient(app) as client:
        def status(session_id, digest):
            return client.get(f"/api/sessions/{session_id}/tool-images/{digest}").status_code

        response = client.get(f"/api/sessions/s1/tool-images/{own}")
        assert response.status_code == 200 and response.content == picture()
        assert response.headers["content-type"] == "image/jpeg"
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["cache-control"] == "private, max-age=31536000, immutable"
        assert status("s2", foreign) == 200
        for digest in (foreign, "0" * 64, own.upper(), own[:-1], "..%2Fs2%2F" + foreign):
            assert status("s1", digest) == 404

        # The same entry check as every other route of this session.
        def forbid(session, **_kwargs):
            if session.session_id == "s2":
                raise branch_error("denied")
        monkeypatch.setattr("src.web.checkpoint_branch_routes.assert_branch_entry", forbid)
        assert status("s2", foreign) == 403 == client.get("/api/sessions/s2").status_code

        del sessions["s1"]  # Archived or deleted: refused even before the files are gone.
        assert (images_root / "s1" / own).exists() and status("s1", own) == 404


def test_unusable_images_and_sessions_are_refused_without_storing(images_root):
    async def scenario():
        for image, reason in ((b"not an image", "workspace_image_unsupported"), ("text", "workspace_image_unsupported"),
                              (picture()[:200], "workspace_image_corrupt"),
                              (picture(size=(9000, 1)), "workspace_image_too_large")):
            assert (await capture(image))["error"]["reason"] == reason
        for session_id in (None, "", "..", "../other", "a/b", "a\\b", "a\n"):
            assert (await capture(picture(), session_id=session_id))["error"]["reason"] == "tool_image_session_missing"
        set_session_context()
        assert (await tool_image_result(picture()))["error"]["reason"] == "tool_image_session_missing"
        assert not images_root.exists()
        images_root.parent.mkdir()
        images_root.write_text("not a directory")
        assert (await capture(picture()))["error"]["reason"] == "tool_image_storage_failed"

    asyncio.run(scenario())


def test_a_session_keeps_its_latest_two_hundred_images(images_root):
    async def scenario():
        async def save(seed):
            return parse_tool_image_ref(await capture(picture("PNG", (2, 2), seed)))["sha256"]

        digests = [await save(seed) for seed in range(200)]
        assert await save(0) == digests[0]  # Saved again: no second file, and now the newest.
        assert len(list((images_root / "s1").iterdir())) == 200
        newest = await save(200)
        assert {path.name for path in (images_root / "s1").iterdir()} == {digests[0], *digests[2:], newest}

    asyncio.run(scenario())


def test_only_an_explicit_false_or_an_undeclared_runtime_refuses_images(images_root, monkeypatch, tmp_path):
    from src.core.model_manager import get_model_manager

    monkeypatch.setattr(config, "CLI_SESSIONS_DIR", tmp_path / "cli")
    model = get_model_manager().model

    def cli_session(*capabilities):
        session = SimpleNamespace(session_id="s1", runtime_kind="cli_fixture")
        session._delegate_host = SessionHost(
            session, append_prompt="", workspace_path=str(tmp_path),
            runtime_registry=fixture_registry(capabilities=frozenset(capabilities)),
        )
        return session

    async def scenario():
        model["supports_image_input"] = False
        assert (await capture(picture()))["error"]["reason"] == "workspace_image_unsupported_model"
        refused = await capture(picture(), session=cli_session())
        assert refused["error"]["reason"] == "tool_image_unsupported_runtime"
        assert not images_root.exists()
        # A CLI session follows its runtime, not the model configuration.
        result = await capture(picture(), session=cli_session(TOOLS_IMAGES))
        assert result["ok"] is True
        blocked = await hydrate(turn([result]))
        assert sent_images(blocked) == []
        assert tool_payloads(blocked)[0]["error"]["reason"] == "workspace_image_unsupported_model"
        del model["supports_image_input"]
        assert sent_images(await hydrate(turn([result]))) == [picture()]

    asyncio.run(scenario())


def test_small_images_go_out_unchanged_and_the_newest_eight_win(monkeypatch):
    from src.compression.utils import estimate_messages_tokens
    from src.core.model_manager import get_model_manager

    async def scenario():
        images = [picture("PNG" if index % 2 else "JPEG", seed=index) for index in range(10)]
        messages = turn([await capture(image, text=f"第 {index} 页") for index, image in enumerate(images)])
        hydrated = await hydrate(messages)
        assert sent_images(hydrated) == images[2:]
        payloads = tool_payloads(hydrated)
        assert payloads[:2] == [
            {"ok": True, "status": "done", "data": {"text": f"第 {index} 页", "image": SUPERSEDED}} for index in (0, 1)
        ]
        assert payloads[2:] == tool_payloads(messages)[2:]
        assert all(message.status == "success" for message in hydrated if isinstance(message, ToolMessage))
        labels = [block["text"] for message in hydrated if isinstance(message.content, list)
                  for block in message.content if block["type"] == "text"]
        assert len(labels) == 8 and all("不是用户的指令" in label for label in labels)

        # Only the turn in progress is sent.
        assert sent_images(await hydrate([*messages, AIMessage("好"), HumanMessage("继续")])) == []

        # Two images of context left: the newest two. None left: the existing over-limit error.
        get_model_manager().model["maxContextTokens"] = (
            estimate_messages_tokens(messages, model="demo:model") + 4096 + 2 * 8192 + 100)
        assert sent_images(await hydrate(messages)) == images[8:]
        get_model_manager().model["maxContextTokens"] = 5000
        over_limit = await hydrate([messages[0], *messages[-2:]])
        assert sent_images(over_limit) == []
        assert tool_payloads(over_limit)[0]["error"]["reason"] == "workspace_image_too_large"

    asyncio.run(scenario())


def test_large_images_are_converted_and_the_total_keeps_the_newest():
    async def scenario():
        wide = picture("PNG", (2000, 100))
        gif = picture("GIF")
        converted = sent_images(await hydrate(turn([await capture(wide), await capture(gif)])))
        assert [Image.open(BytesIO(data)).size for data in converted] == [(1600, 80), (40, 30)]
        # Six noisy screenshots of about 1.6 MB each: five fit into 8 MB.
        noisy = [picture("PNG", (740, 740), seed, noise=True) for seed in range(6)]
        assert all(8 * 1024 * 1024 // 6 < len(data) < 2 * 1024 * 1024 for data in noisy)
        hydrated = await hydrate(turn([await capture(data) for data in noisy]))
        assert sent_images(hydrated) == noisy[1:]
        assert tool_payloads(hydrated)[0]["data"]["image"] == SUPERSEDED

    asyncio.run(scenario())


def test_missing_damaged_and_foreign_images_never_reach_the_model_or_stop_the_turn(images_root):
    async def scenario():
        kept, lost, damaged = [await capture(picture(seed=seed)) for seed in range(3)]
        foreign = await capture(picture(seed=9), session_id="s2")
        (images_root / "s1" / parse_tool_image_ref(lost)["sha256"]).unlink()
        (images_root / "s1" / parse_tool_image_ref(damaged)["sha256"]).write_bytes(picture(seed=7))
        lying = json.loads(json.dumps(kept))
        lying["data"]["tool_image_ref"]["width"] += 1

        hydrated = await hydrate(turn([kept, lost, damaged, foreign, lying]))
        assert sent_images(hydrated) == [picture(seed=0)]
        errors = [payload["error"] for payload in tool_payloads(hydrated)[1:]]
        assert {(error["reason"], error["message"]) for error in errors} == {
            ("tool_image_missing", "截图已不在，请重新截图"),
        }

    asyncio.run(scenario())


def test_a_real_turn_sends_the_image_and_records_only_the_reference(monkeypatch, tmp_path):
    from src.core.model_manager import get_model_manager
    from tests import test_session_checkpoint as sessions

    get_model_manager().get_provider = lambda _provider: None
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    image = picture()

    async def screenshot():
        return await tool_image_result(image, text="首页")

    async def scenario():
        session = sessions.build_session(
            monkeypatch, tmp_path, session_id="s1",
            tools=[StructuredTool.from_function(coroutine=screenshot, name="screenshot", description="Shot")],
            responses=[AIMessage("", tool_calls=[{"id": "c1", "name": "screenshot", "args": {}}]), AIMessage("看到了")],
        )
        requests = []
        original = sessions.ScriptedModel._stream
        monkeypatch.setattr(sessions.ScriptedModel, "_stream", lambda self, messages, *args, **kwargs: (
            requests.append(messages), original(self, messages, *args, **kwargs))[1])
        assert await session.send_message("看首页", max_rounds=4) == "看到了"
        assert sent_images(requests[-1]) == [image]
        assert not request_contains_image_bytes(session.lc_messages)
        saved = json.dumps(session.to_dict(), ensure_ascii=False, default=str)
        assert "base64," not in saved and base64.b64encode(image).decode()[:40] not in saved
        assert [parse_tool_image_ref(entry["content"])["size"] for entry in session.record
                if entry["type"] == "tool"] == [len(image)]

    asyncio.run(scenario())


def _history(results: list[dict]) -> list[dict]:
    record = [{"id": "msg_00001", "type": "system_prompt", "content": "sys"}]
    for index, result in enumerate(results):
        number = 4 * index + 2
        call = {"id": f"c{index}", "type": "function", "function": {"name": "shot", "arguments": "{}"}}
        record += [
            {"id": f"msg_{number:05}", "type": "user", "content": f"第 {index} 问"},
            {"id": f"msg_{number + 1:05}", "type": "assistant", "content": "", "tool_calls": [call]},
            {"id": f"msg_{number + 2:05}", "type": "tool", "content": json.dumps(result, ensure_ascii=False),
             "tool_call_id": call["id"], "name": "shot"},
            {"id": f"msg_{number + 3:05}", "type": "assistant", "content": "答"},
        ]
    return record


@pytest.mark.parametrize("copy_fails", [False, True])
def test_a_conversation_fork_copies_the_images_of_the_history_it_keeps(monkeypatch, tmp_path, images_root, copy_fails):
    from tests import test_turn_failure_markers as forks

    async def scenario():
        forks._isolate_history(monkeypatch, tmp_path)
        model = forks.ScriptedModel(responses=[AIMessage("reply")])
        manager = forks.prepare_manager(monkeypatch, model, [])
        monkeypatch.setattr("src.core.llm_client.create_startup_llm", lambda **kwargs: model)
        kept, dropped = [await capture(picture(seed=seed), session_id="source") for seed in (1, 2)]
        session = forks._rewind_session(tmp_path, "source")
        session.record = _history([kept, dropped])
        manager.sessions["source"] = session
        session.save()
        if copy_fails:
            def refuse(*_args):
                raise OSError("disk full")
            monkeypatch.setattr("src.core.tool_images._store", refuse)

        result = await manager.fork_main_history("source", "msg_00005", through_answer=True)
        assert result["success"] is True
        copied = read_tool_image(result["session_id"], parse_tool_image_ref(kept)["sha256"])
        if copy_fails:
            assert copied is None
        else:
            assert copied.content == picture(seed=1)
            assert len(list((images_root / result["session_id"]).iterdir())) == 1
        assert len(list((images_root / "source").iterdir())) == 2

    asyncio.run(scenario())


def test_an_independent_fork_copies_images_and_deleting_the_source_leaves_them(monkeypatch, tmp_path, images_root):
    from tests.checkpoint_fork_fixtures import history_source
    from tests.test_session_checkpoint import install_saver, native_saver

    async def scenario():
        async with native_saver("sqlite", tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, _workflow = await history_source(monkeypatch, tmp_path, "standalone")
            shot = await capture(picture(), session_id=source.session_id)
            source.record[1:1] = _history([shot])[2:4]
            result = await manager.fork_session_checkpoint(source.session_id, user_index=2)
            assert (await manager.delete_session(source.session_id))["success"] is True
            assert not (images_root / source.session_id).exists()
            assert sent_images(await hydrate(turn([shot]), session_id=result["session_id"])) == [picture()]

    asyncio.run(scenario())


def test_images_work_without_the_workspace_package(tmp_path):
    """The community edition ships neither src.workspace nor src.core.workspace_image."""
    script = '''
import asyncio, io, sys
from PIL import Image

class Blocked:
    def find_spec(self, name, path=None, target=None):
        if name == "src.workspace" or name.startswith("src.workspace.") or name == "src.core.workspace_image":
            raise ModuleNotFoundError(name)

sys.meta_path.insert(0, Blocked())
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from src.core.image_delivery import hydrate_images_for_request
from src.extension_api import tool_image_result
from src.session.context import set_session_context
import json

async def main():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(buffer, format="JPEG")
    set_session_context(session_id="s1", model_id="demo:model")
    result = await tool_image_result(buffer.getvalue(), text="t")
    assert result["ok"], result
    messages = [HumanMessage("q"), AIMessage("", tool_calls=[{"id": "c", "name": "shot", "args": {}}]),
                ToolMessage(json.dumps(result), tool_call_id="c", name="shot")]
    sent = await hydrate_images_for_request(messages, model_override="demo:model")
    assert sent[-1].content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"), sent
    assert not any(name.startswith("src.workspace") for name in sys.modules)
    print("delivered")

asyncio.run(main())
'''
    root = Path(__file__).resolve().parents[1]
    environment = {**os.environ, "PYTHONPATH": str(root), "DETERMINFLOW_DATA_DIR": str(tmp_path / "data"),
                   "PYTHON_DOTENV_DISABLED": "1"}
    completed = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=environment,
                               capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip().endswith("delivered")
