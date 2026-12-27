"""阶段 C：会话令牌、按组放行、loopback 入口与无状态 stdio MCP 桥。"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.tools import StructuredTool
from PIL import Image
from pydantic import BaseModel, Field

from src.agent.session import AgentSession
from src.cli_agent import FROZEN_BRIDGE_ARGUMENT, bridge_server
from src.cli_agent.bridge_routes import router
from src.cli_agent.session_tokens import SessionTokenRegistry, session_tokens
from src.cli_agent.tool_bridge_policy import (
    BRIDGE_DESCRIPTION_PREFIX,
    bridged_tools,
    describe_bridged_tool,
    tool_prompt_lines,
)
from src.core.tool_images import parse_tool_image_ref
from src.extension_api import TOOLS_IMAGES, tool_image_result
from src.session.context import get_session_context
from src.session_runtime.host import SessionHost
from tests.session_runtime_fixture import fixture_registry


class EchoArgs(BaseModel):
    text: str = Field(description="要回显的文本")
    times: int = 1


async def _echo(text: str, times: int = 1) -> str:
    ctx = get_session_context()
    return json.dumps({"session_id": ctx.get("session_id"), "parent_id": ctx.get("parent_id"),
                       "tool_call_id": ctx.get("tool_call_id"), "text": text * times}, ensure_ascii=False)


def echo_tool(name: str = "echo") -> StructuredTool:
    return StructuredTool(name=name, description="回显文本。\n第二行细节", args_schema=EchoArgs, coroutine=_echo)


def test_session_tokens_hash_only_and_rotate():
    registry = SessionTokenRegistry()
    first = registry.issue("s1")
    assert registry.resolve(first) == "s1" and registry.has("s1")
    second = registry.issue("s1")
    assert registry.resolve(first) is None and registry.resolve(second) == "s1"
    registry.revoke("s1")
    assert registry.resolve(second) is None and not registry.has("s1")
    assert first not in str(vars(registry))


def test_bridge_policy_removes_cli_owned_and_forbidden_groups():
    registry = SimpleNamespace(get_tool_group_id=lambda name: {
        "read_file": "coding", "execute_command": "coding", "ask_user": "coding",
        "send_message": "session_main", "delete_session": "session_main",
        "update_system_prompt": "config", "list_agent_types": "config", "cronjob": "cron",
    }.get(name, "__ungrouped__"))
    tools = [SimpleNamespace(name=n, description="d") for n in (
        "send_message", "read_file", "complete_task", "delete_session", "update_system_prompt",
        "list_agent_types", "execute_command", "ask_user", "cronjob", "get_task_status", "complete_node_task",
    )]
    assert [t.name for t in bridged_tools(tools, registry)] == [
        "send_message", "complete_task", "list_agent_types", "get_task_status",
    ]
    assert [t.name for t in bridged_tools(tools, None)] == [
        "send_message", "complete_task", "list_agent_types", "get_task_status",
    ]
    interactive_main = SimpleNamespace(
        session_type="main",
        runtime_scope="interactive",
        lifecycle_profile="task",
    )
    assert [t.name for t in bridged_tools(tools, registry, session=interactive_main)] == [
        "send_message", "complete_task", "list_agent_types", "ask_user", "get_task_status",
    ]
    assert [t.name for t in bridged_tools(tools, None, session=interactive_main)] == [
        "send_message", "complete_task", "list_agent_types", "ask_user", "get_task_status",
    ]
    sub_session = SimpleNamespace(
        session_type="sub",
        runtime_scope="interactive",
        lifecycle_profile="task",
    )
    workflow_main = SimpleNamespace(
        session_type="main",
        runtime_scope="workflow",
        lifecycle_profile="task",
    )
    assert [t.name for t in bridged_tools(tools, registry, session=sub_session)] == [
        "send_message", "complete_task", "list_agent_types", "get_task_status",
    ]
    assert [t.name for t in bridged_tools(tools, registry, session=workflow_main)] == [
        "send_message", "complete_task", "list_agent_types", "get_task_status",
    ]
    assert tool_prompt_lines([echo_tool()]) == "- echo：回显文本。"


def test_bridged_tool_description_prefix_keeps_schema():
    tool = echo_tool()
    described = describe_bridged_tool(tool)
    assert described["name"] == "echo"
    assert described["description"] == f"{BRIDGE_DESCRIPTION_PREFIX}回显文本。\n第二行细节"
    assert described["input_schema"] == EchoArgs.model_json_schema()


@pytest.fixture
def bridge_app(tmp_path, monkeypatch):
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    session = AgentSession(session_id="cli-sub", session_type="sub", parent_id="main-1", agent_type="t",
                           workspace_path=str(tmp_path))
    monkeypatch.setattr("src.config.CLI_SESSIONS_DIR", tmp_path / "cli-sessions")
    host = SessionHost(session, append_prompt="", workspace_path=str(tmp_path))
    runtime = SimpleNamespace(kind="cli_fixture")
    session.attach_delegate_runtime(runtime, host=host, tools=[echo_tool()])
    app = FastAPI()
    app.include_router(router)
    app.state.session_manager = SimpleNamespace(sessions={session.session_id: session})
    token = session_tokens.issue(session.session_id)
    yield SimpleNamespace(app=app, session=session, token=token)
    session_tokens.revoke(session.session_id)


def test_bridge_routes_require_loopback_and_token(bridge_app):
    headers = {"Authorization": f"Bearer {bridge_app.token}"}
    with TestClient(bridge_app.app, client=("127.0.0.1", 40000)) as client:
        assert client.get("/api/cli-bridge/tools").status_code == 401
        assert client.get("/api/cli-bridge/tools", headers={"Authorization": "Bearer nope"}).status_code == 401
        listed = client.get("/api/cli-bridge/tools", headers=headers)
        assert listed.status_code == 200
        body = listed.json()
        assert body["server"] == "determinflow" and body["session_id"] == "cli-sub"
        assert body["tools"][0]["description"].startswith(BRIDGE_DESCRIPTION_PREFIX)
        assert body["tools"][0]["input_schema"] == EchoArgs.model_json_schema()
        called = client.post("/api/cli-bridge/call", headers=headers,
                             json={"name": "echo", "arguments": {"text": "嗨", "times": 2}, "call_id": "call-9"})
        assert called.status_code == 200
        payload = called.json()
        assert payload["is_error"] is False
        content = json.loads(payload["content"])
        assert content == {"session_id": "cli-sub", "parent_id": "main-1", "tool_call_id": "call-9", "text": "嗨嗨"}
        assert bridge_app.session.delegate_bridge_calls == ["echo"]
        missing = client.post("/api/cli-bridge/call", headers=headers, json={"name": "nope", "arguments": {}})
        assert missing.json()["is_error"] is True
        bad_args = client.post("/api/cli-bridge/call", headers=headers, json={"name": "echo", "arguments": {}})
        assert bad_args.json()["is_error"] is True and "工具执行失败" in bad_args.json()["content"]
    with TestClient(bridge_app.app, client=("10.0.0.8", 40000)) as remote:
        assert remote.get("/api/cli-bridge/tools", headers=headers).status_code == 403
    session_tokens.revoke("cli-sub")
    with TestClient(bridge_app.app, client=("127.0.0.1", 40000)) as client:
        assert client.get("/api/cli-bridge/tools", headers=headers).status_code == 401


def test_bridge_server_handlers_forward_token_and_results(tmp_path):
    token_path = tmp_path / "token"
    token_path.write_text("secret-token\n", encoding="utf-8")
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/api/cli-bridge/tools":
            return httpx.Response(200, json={"tools": [{"name": "echo", "description": "来自 DeterminFlow 的工具：回显",
                                                         "input_schema": EchoArgs.model_json_schema()}]})
        body = json.loads(request.content)
        return httpx.Response(200, json={"content": f"ran {body['name']} {body['arguments']['text']}", "is_error": False})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            url = "http://127.0.0.1:8020/api/cli-bridge"
            tools = await bridge_server.fetch_tools(client, url=url, token_path=str(token_path))
            result = await bridge_server.call_remote(client, "echo", {"text": "x"}, url=url, token_path=str(token_path))
            return tools, result

    tools, result = asyncio.run(scenario())
    assert tools[0].name == "echo" and tools[0].inputSchema == EchoArgs.model_json_schema()
    assert result.isError is False and result.content[0].text == "ran echo x"
    assert all(req.headers["authorization"] == "Bearer secret-token" for req in seen)


class _BridgeStub(BaseHTTPRequestHandler):
    def _reply(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        return self.headers.get("Authorization") == f"Bearer {self.server.token}"  # type: ignore[attr-defined]

    def do_GET(self):  # noqa: N802
        if not self._authorized():
            return self._reply(401, {"detail": "bad token"})
        self._reply(200, {"tools": [{"name": "echo", "description": "来自 DeterminFlow 的工具：回显",
                                      "input_schema": EchoArgs.model_json_schema()}]})

    def do_POST(self):  # noqa: N802
        if not self._authorized():
            return self._reply(401, {"detail": "bad token"})
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        self.server.calls.append(body)  # type: ignore[attr-defined]
        self._reply(200, {"content": f"echo:{body['arguments'].get('text', '')}", "is_error": False})

    def log_message(self, *_args):
        return None


@pytest.mark.parametrize("args", [
    ["-I", str(Path(bridge_server.__file__))],
    ["-m", "desktop.python.entrypoint", FROZEN_BRIDGE_ARGUMENT],
], ids=["script", "backend-entry"])
def test_bridge_server_process_speaks_stdio_mcp(tmp_path, args):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    token_path = tmp_path / "token"
    token_path.write_text("bridge-token", encoding="utf-8")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _BridgeStub)
    server.token = "bridge-token"  # type: ignore[attr-defined]
    server.calls = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        params = StdioServerParameters(
            command=sys.executable,
            args=args,
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                 "DETERMINFLOW_BRIDGE_URL": f"http://127.0.0.1:{server.server_port}/api/cli-bridge",
                 "DETERMINFLOW_SESSION_TOKEN_FILE": str(token_path)},
            cwd=str(tmp_path),
        )

        async def scenario():
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    init = await session.initialize()
                    listed = await session.list_tools()
                    called = await session.call_tool("echo", {"text": "桥"})
                    return init.serverInfo.name, listed.tools, called

        name, tools, called = asyncio.run(asyncio.wait_for(scenario(), timeout=60))
    finally:
        server.shutdown()
        server.server_close()
    assert name == "determinflow"
    assert [tool.name for tool in tools] == ["echo"]
    assert tools[0].description.startswith(BRIDGE_DESCRIPTION_PREFIX)
    assert called.isError is False and called.content[0].text == "echo:桥"
    assert server.calls == [{"name": "echo", "arguments": {"text": "桥"}}]  # type: ignore[attr-defined]


def test_bridge_server_reaches_loopback_when_env_proxy_is_unreachable(tmp_path):
    # 父进程往往带有 NO_PROXY=127.0.0.1。这里从子进程环境里去掉 NO_PROXY，
    # 并把 HTTP_PROXY 指到一个拒绝连接的地址。桥如果仍信任环境代理，这次访问会失败。
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    token_path = tmp_path / "token"
    token_path.write_text("bridge-token", encoding="utf-8")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _BridgeStub)
    server.token = "bridge-token"  # type: ignore[attr-defined]
    server.calls = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = os.environ.copy()
        for key in ("NO_PROXY", "no_proxy"):
            env.pop(key, None)
        dead_proxy = "http://127.0.0.1:9"
        for key in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
            env[key] = dead_proxy
        env["DETERMINFLOW_BRIDGE_URL"] = f"http://127.0.0.1:{server.server_port}/api/cli-bridge"
        env["DETERMINFLOW_SESSION_TOKEN_FILE"] = str(token_path)
        params = StdioServerParameters(
            command=sys.executable,
            args=["-I", str(Path(bridge_server.__file__))],
            env=env,
            cwd=str(tmp_path),
        )

        async def scenario():
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    return await session.list_tools()

        listed = asyncio.run(asyncio.wait_for(scenario(), timeout=30))
    finally:
        server.shutdown()
        server.server_close()
    assert [tool.name for tool in listed.tools] == ["echo"]


def test_cli_adapter_prompt_embeds_agent_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    from src.prompts.manager import PromptManager
    from src.session.prompt_builder import PromptBuilder

    session = AgentSession(session_id="cli-main", session_type="main", agent_type="main",
                           workspace_path=str(tmp_path), system_prompt="INNER")
    builder = PromptBuilder(PromptManager())
    from src.cli_agent.session_factory import build_append_prompt
    prompt = build_append_prompt(builder, session, SimpleNamespace(description="主代理"), [echo_tool("send_message")])
    assert "会话 cli-main 运行，Agent 类型 main：主代理" in prompt
    assert f"工作目录：{tmp_path}" in prompt and "身份：Main" in prompt
    assert "- send_message：回显文本。" in prompt
    assert "create_sub_session" in prompt and "CLI 自带的委派工具已关闭" in prompt
    assert prompt.rstrip().endswith("以下是本 Agent 的职责、Skill 与 Rule：\n\nINNER")
    fallback = build_append_prompt(None, session, None, [])
    assert "INNER" in fallback and "没有可经桥使用" in fallback


@pytest.mark.parametrize("enabled", [False, True])
def test_bridge_routes_follow_the_cli_switch(monkeypatch, enabled):
    from src import config
    from src.web_server import create_app

    monkeypatch.setattr(config, "CLI_AGENT_SESSIONS_ENABLED", enabled)
    status = TestClient(create_app()).get("/api/cli-bridge/tools").status_code
    assert (status != 404) is enabled


def _picture(color: str, size=(40, 30)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture
def image_session(tmp_path, monkeypatch):
    """带截图工具的 CLI 会话。shots 依次给出每次截图的图片和说明，run 是运行时执行的一轮。"""
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr("src.config.CLI_SESSIONS_DIR", tmp_path / "cli-sessions")
    monkeypatch.setattr("src.config.CLI_AGENT_IDLE_UNLOAD_SECONDS", 0)
    monkeypatch.setattr("src.config.DATA_DIR", tmp_path / "data")
    # 账号和模型的可用性检查由 test_cli_agent_gates.py 覆盖。
    monkeypatch.setattr("src.session_runtime.host.check_attachment", lambda *_args: None)
    shots: list[tuple[bytes, str]] = []

    async def screenshot() -> dict:
        return await tool_image_result(shots[0][0], text=shots.pop(0)[1])

    async def stored() -> str:
        return shots.pop(0)

    def make(*capabilities, run=None, session_id="cli-shots"):
        session = AgentSession(session_id=session_id, session_type="main", agent_type="t", workspace_path=str(tmp_path))
        host = SessionHost(session, append_prompt="", workspace_path=str(tmp_path),
                           runtime_registry=fixture_registry(capabilities=frozenset(capabilities)))
        runtime = SimpleNamespace(run_turn=lambda _content: run(host))
        tools = [StructuredTool.from_function(coroutine=screenshot, name="browser_screenshot", description="截图"),
                 StructuredTool.from_function(coroutine=stored, name="stored", description="原样返回")]
        session.attach_delegate_runtime(runtime, host=host, tools=tools, kind="cli_fixture")
        app = FastAPI()
        app.include_router(router)
        app.state.session_manager = SimpleNamespace(sessions={session.session_id: session})
        token_path = tmp_path / "token"

        async def call(name="browser_screenshot"):
            """新版 bridge_server 经真实入口调用一次，返回 MCP 结果和 /call 的原始返回。"""
            token_path.write_text(session_tokens.issue(session.session_id), encoding="utf-8")
            replies = []

            async def keep(response):
                await response.aread()
                replies.append(response.json())

            transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 40000))
            async with httpx.AsyncClient(transport=transport, event_hooks={"response": [keep]}) as client:
                result = await bridge_server.call_remote(
                    client, name, {}, url="http://test/api/cli-bridge", token_path=str(token_path))
            return result, replies[0]

        return SimpleNamespace(session=session, host=host, call=call)

    yield SimpleNamespace(make=make, shots=shots, images=tmp_path / "data" / "tool-images")
    session_tokens.revoke("cli-shots")
    session_tokens.revoke("other")


def test_bridge_sends_images_after_the_text_only_when_the_runtime_accepts_them(image_session):
    image, wide = _picture("red"), _picture("blue", (2000, 100))

    async def scenario():
        cli = image_session.make(TOOLS_IMAGES)
        image_session.shots.extend([(image, "首页"), (wide, "长图")])
        result, reply = await cli.call()
        assert [part.type for part in result.content] == ["text", "image"] and result.isError is False
        text, picture = result.content
        assert (base64.b64decode(picture.data), picture.mimeType) == (image, "image/jpeg")
        # 旧版 bridge_server 只读 content 和 is_error。
        assert reply["content"] == text.text and reply["is_error"] is False
        ref = parse_tool_image_ref(text.text)
        assert ref["size"] == len(image) and picture.data not in text.text
        # 过大的图与原生会话一样先转换。
        converted = (await cli.call())[0].content[1]
        assert Image.open(BytesIO(base64.b64decode(converted.data))).size == (1600, 80)

        # 别的会话的引用、已清理的图片、没有声明能力的运行时：只有原样的文字。
        for session in (image_session.make(TOOLS_IMAGES, session_id="other"), image_session.make()):
            image_session.shots.append(text.text)
            result, reply = await session.call("stored")
            assert [part.text for part in result.content] == [text.text] and "images" not in reply
        cli = image_session.make(TOOLS_IMAGES)
        (image_session.images / "cli-shots" / ref["sha256"]).unlink()
        image_session.shots.append(text.text)
        result, reply = await cli.call("stored")
        assert [part.text for part in result.content] == [text.text] and "images" not in reply

        image_session.shots.append((image, "首页"))
        refused = (await image_session.make().call())[0].content
        assert json.loads(refused[0].text)["error"]["reason"] == "tool_image_unsupported_runtime" and len(refused) == 1

    asyncio.run(scenario())


def test_core_restores_the_result_text_a_cli_drops_for_images(image_session):
    success = '{"success": true}'
    failure = json.dumps({"ok": False, "error": {"code": "unavailable", "reason": "busy", "message": "忙", "retry": "stop"}})
    turns, events, delivered = [], [], []

    async def shoot(cli, color, text=""):
        image_session.shots.append((_picture(color), text))
        delivered.append((await cli.call())[0].content[0].text)
        return delivered[-1]

    async def report(host, call_id, text, *, name="browser_screenshot", status="completed"):
        """与适配代码一样，事件截到 2000 字符，记录写全文。"""
        await host.emit({"type": "tool_end", "name": name, "run_id": call_id, "status": status, "result": text[:2000]})
        await host.append_projection({"type": "tool", "content": text, "name": name,
                                      "tool_call_id": call_id, "tool_status": status})

    async def run(host):
        return await turns.pop(0)(host)

    async def collect(event):
        if event["type"] == "tool_end":
            events.append((event["run_id"], event["result"]))

    async def scenario():
        cli = image_session.make(TOOLS_IMAGES, run=run)

        async def dropped(host):
            first = await shoot(cli, "red", '引号"和换行\n' * 1000)
            second = await shoot(cli, "blue")
            await report(host, "other-tool", success, name="browser_click")
            await report(host, "denied", "用户拒绝", status="failed")
            await report(host, "busy", failure)
            await report(host, "c1", success)
            await report(host, "c2", success)
            await report(host, "c3", success)
            assert events == [("other-tool", success), ("denied", "用户拒绝"), ("busy", failure),
                              ("c1", first), ("c2", second), ("c3", success)]
            return "好"

        async def kept(host):
            # 两次截图倒序带回引用，各自消掉自己那条；之后缺文字的才是第三次。
            first, second, third = [await shoot(cli, color) for color in ("red", "blue", "green")]
            await report(host, "k2", second)
            await report(host, "k1", first)
            await report(host, "k3", success)
            assert events[-3:] == [("k2", second), ("k1", first), ("k3", third)]
            return "好"

        async def failed(_host):
            await shoot(cli, "red")
            raise RuntimeError("CLI 退出")

        async def interrupted(_host):
            await shoot(cli, "red")
            cli.session._abort_requested = True
            raise asyncio.CancelledError

        async def left_over(_host):
            await shoot(cli, "red")
            return "好"

        async def clean(host):
            await report(host, f"n{len(events)}", success)
            assert events[-1][1] == success
            return "好"

        turns.extend([dropped, kept])
        for _ in range(2):
            await cli.session.send_message("截图", event_callback=collect)
        for ending in (failed, interrupted, left_over):
            turns.append(ending)
            try:
                await cli.session.send_message("截图", event_callback=collect)
            except RuntimeError:
                assert ending is failed
            turns.append(clean)
            await cli.session.send_message("继续", event_callback=collect)
        assert turns == [] and len(events) == 12

        recorded = [(entry["tool_call_id"], entry["content"]) for entry in cli.session.record if entry["type"] == "tool"]
        assert recorded == events
        assert all(parse_tool_image_ref(text) for text in delivered)
        saved = json.dumps(cli.session.to_dict(), ensure_ascii=False, default=str)
        assert all(base64.b64encode(_picture(color)).decode()[-60:] not in saved for color in ("red", "blue", "green"))

    asyncio.run(scenario())
