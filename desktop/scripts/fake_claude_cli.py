"""Stand-in for the `claude` program, used by smoke_cli_sessions.py.

It has no model and no login. Each turn starts the MCP server named in --mcp-config, calls one
DeterminFlow tool through it and answers with the result. Standard library only.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

VERSION = "2.1.286 (Claude Code)"
SERVER = "determinflow"
TOOL = "list_agent_types"
ANSWER = "CLI smoke finished"


def _emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _option(arguments: list[str], name: str) -> str:
    for index, item in enumerate(arguments):
        if item == name:
            return arguments[index + 1]
        if item.startswith(f"{name}="):
            return item.split("=", 1)[1]
    return ""


def call_tool(config_path: str) -> str:
    """Speak just enough MCP to list the tools and call one of them."""
    server = json.loads(Path(config_path).read_text(encoding="utf-8"))["mcpServers"][SERVER]
    process = subprocess.Popen(
        [server["command"], *server["args"]],
        env={**os.environ, **server["env"]},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )

    def send(message: dict) -> None:
        process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        process.stdin.flush()

    def request(number: int, method: str, params: dict) -> dict:
        send({"id": number, "method": method, "params": params})
        for line in process.stdout:
            message = json.loads(line)
            if message.get("id") == number:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message["result"]
        raise RuntimeError(f"{method}: tool bridge closed its output")

    try:
        request(1, "initialize", {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "fake-claude", "version": "1"},
        })
        send({"method": "notifications/initialized"})
        names = [tool["name"] for tool in request(2, "tools/list", {})["tools"]]
        if TOOL not in names:
            raise RuntimeError(f"tool bridge does not offer {TOOL}: {names}")
        result = request(3, "tools/call", {"name": TOOL, "arguments": {}})
        text = "".join(item.get("text", "") for item in result["content"])
        if result.get("isError"):
            raise RuntimeError(f"{TOOL}: {text}")
        return text
    finally:
        process.stdin.close()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def run_turn(arguments: list[str], session_id: str) -> None:
    base = {"session_id": session_id}
    model = _option(arguments, "--model") or "smoke"

    def message(role: str, content: list[dict]) -> None:
        body = {"role": role, "content": content}
        if role == "assistant":
            body.update({
                "id": f"msg_{uuid.uuid4().hex[:8]}",
                "model": model,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            })
        _emit({"type": role, "parent_tool_use_id": None, "message": body, "uuid": str(uuid.uuid4()), **base})

    _emit({
        "type": "system", "subtype": "init", "model": model, "cwd": os.getcwd(), "tools": [],
        "mcp_servers": [{"name": SERVER, "status": "connected"}], "permissionMode": "bypassPermissions",
        "uuid": str(uuid.uuid4()), **base,
    })
    tool_id = f"toolu_{uuid.uuid4().hex[:8]}"
    message("assistant", [{"type": "tool_use", "id": tool_id, "name": f"mcp__{SERVER}__{TOOL}", "input": {}}])
    try:
        output, failed = call_tool(_option(arguments, "--mcp-config")), False
    except Exception as error:  # Report every failure to the smoke test through the session.
        output, failed = f"{type(error).__name__}: {error}", True
    message("user", [{"type": "tool_result", "tool_use_id": tool_id, "content": output, "is_error": failed}])
    answer = f"tool bridge failed: {output}" if failed else ANSWER
    message("assistant", [{"type": "text", "text": answer}])
    _emit({
        "type": "result", "subtype": "success", "duration_ms": 1, "duration_api_ms": 1, "is_error": failed,
        "num_turns": 1, "result": answer, "total_cost_usd": 0.0,
        "usage": {"input_tokens": 1, "output_tokens": 1}, "errors": [answer] if failed else [],
        "uuid": str(uuid.uuid4()), **base,
    })


def main(arguments: list[str]) -> int:
    if arguments[:1] in (["-v"], ["--version"]):
        print(VERSION)
        return 0
    if arguments[:2] == ["auth", "status"]:
        _emit({"loggedIn": True, "authMethod": "smoke"})
        return 0
    session_id = _option(arguments, "--session-id") or _option(arguments, "--resume") or str(uuid.uuid4())
    for line in sys.stdin:
        incoming = json.loads(line)
        if incoming.get("type") == "control_request":
            _emit({"type": "control_response", "response": {
                "subtype": "success", "request_id": incoming.get("request_id"), "response": {"commands": []},
            }})
        elif incoming.get("type") == "user":
            run_turn(arguments, session_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
