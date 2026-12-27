#!/usr/bin/env python3
"""DeterminFlow 工具桥：无状态 stdio MCP server，每个 CLI 会话一个。

把 MCP 协议翻译成对 DF 的两种请求：要清单、转调用。令牌从 0600 文件读取，
不进命令行；没有工具专属逻辑、名字映射、结果改写、缓存或重试。
本脚本由 CLI 用 `python -I` 直接拉起；打包后由后端程序的入口带专用参数调用 `run`。
只依赖 httpx 与 mcp。
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import httpx
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

SERVER_NAME = "determinflow"
TOKEN_FILE_ENV = "DETERMINFLOW_SESSION_TOKEN_FILE"
BRIDGE_URL_ENV = "DETERMINFLOW_BRIDGE_URL"


def read_token(path: str | None = None) -> str:
    token_path = path or os.environ.get(TOKEN_FILE_ENV, "")
    if not token_path:
        raise RuntimeError(f"缺少 {TOKEN_FILE_ENV}")
    return Path(token_path).read_text(encoding="utf-8").strip()


def bridge_url(url: str | None = None) -> str:
    value = (url or os.environ.get(BRIDGE_URL_ENV, "")).strip().rstrip("/")
    if not value:
        raise RuntimeError(f"缺少 {BRIDGE_URL_ENV}")
    return value


def _headers(token_path: str | None = None) -> dict[str, str]:
    return {"Authorization": f"Bearer {read_token(token_path)}"}


async def fetch_tools(client: httpx.AsyncClient, *, url: str | None = None, token_path: str | None = None) -> list[types.Tool]:
    response = await client.get(f"{bridge_url(url)}/tools", headers=_headers(token_path))
    response.raise_for_status()
    payload = response.json()
    tools: list[types.Tool] = []
    for item in payload.get("tools", []):
        tools.append(types.Tool(
            name=item["name"],
            description=item.get("description", ""),
            inputSchema=item.get("input_schema") or {"type": "object", "properties": {}},
        ))
    return tools


async def call_remote(
    client: httpx.AsyncClient,
    name: str,
    arguments: dict[str, Any] | None,
    *,
    url: str | None = None,
    token_path: str | None = None,
) -> types.CallToolResult:
    response = await client.post(
        f"{bridge_url(url)}/call",
        json={"name": name, "arguments": arguments or {}},
        headers=_headers(token_path),
    )
    response.raise_for_status()
    payload = response.json()
    # 旧版后端不返回 images。
    images = [
        types.ImageContent(type="image", data=image["data"], mimeType=image["mime_type"])
        for image in payload.get("images") or []
    ]
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=str(payload.get("content", ""))), *images],
        isError=bool(payload.get("is_error")),
    )


def build_server(client: httpx.AsyncClient, *, url: str | None = None, token_path: str | None = None) -> Server:
    server: Server = Server(SERVER_NAME)

    @server.list_tools()
    async def _list_tools() -> list[types.Tool]:
        return await fetch_tools(client, url=url, token_path=token_path)

    @server.call_tool(validate_input=False)
    async def _call_tool(name: str, arguments: dict[str, Any] | None) -> types.CallToolResult:
        return await call_remote(client, name, arguments, url=url, token_path=token_path)

    return server


async def main() -> None:
    # 等待类工具没有特殊超时上限（设计文档第 9 节），只限制建连时间。
    timeout = httpx.Timeout(connect=10.0, read=None, write=30.0, pool=10.0)
    # 桥只访问本机回环，不能走系统或环境代理。
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        server = build_server(client)
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())


def run() -> None:
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    run()
