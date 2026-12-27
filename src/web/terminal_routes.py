"""Session sidebar terminal REST and WebSocket protocol."""
from __future__ import annotations

import asyncio
import json

from anyio import CancelScope
from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.requests import HTTPConnection

from src.terminal.manager import RootSession, terminal_manager, validate_size
from src.terminal.session import DEFAULT_COLS, DEFAULT_ROWS, Terminal, TerminalError
from src.terminal.watch import Watcher
from src.web.principals import web_principal

router = APIRouter()
_PREFIX = "/api/sessions/{session_id}/terminals"
_CLOSED = 4404


class _Create(BaseModel):
    model_config = ConfigDict(strict=True)
    name: str | None = None
    cwd: str | None = None
    cols: int = DEFAULT_COLS
    rows: int = DEFAULT_ROWS


class _Rename(BaseModel):
    model_config = ConfigDict(strict=True)
    name: str


def _root(connection: HTTPConnection, session_id: str) -> RootSession:
    sessions = getattr(connection.app.state, "session_manager", None)
    return terminal_manager.resolve_root(sessions, session_id, principal=web_principal(connection))


@router.get(_PREFIX)
async def list_terminals(request: Request, session_id: str) -> dict:
    root = _root(request, session_id)
    return {"terminals": [terminal.as_dict(check_foreground=True) for terminal in terminal_manager.list(root.id)]}


@router.post(_PREFIX)
async def create_terminal(request: Request, session_id: str) -> dict:
    root = _root(request, session_id)
    try:
        params = _Create.model_validate_json(await request.body() or b"{}")
    except ValidationError as error:
        raise TerminalError(400, "终端创建参数无效") from error
    # Reading the body can yield while the session is deleted or archived.
    root = _root(request, session_id)
    terminal = await terminal_manager.create(root, **params.model_dump())
    return {"terminal": terminal.as_dict()}


@router.patch(_PREFIX + "/{terminal_id}")
async def rename_terminal(request: Request, session_id: str, terminal_id: str) -> dict:
    root = _root(request, session_id)
    terminal_manager.get(root.id, terminal_id)
    try:
        params = _Rename.model_validate_json(await request.body())
    except ValidationError as error:
        raise TerminalError(400, "终端名称必须是文本") from error
    root = _root(request, session_id)
    return {"terminal": terminal_manager.rename(root.id, terminal_id, params.name).as_dict()}


@router.post(_PREFIX + "/{terminal_id}/restart")
async def restart_terminal(request: Request, session_id: str, terminal_id: str) -> dict:
    root = _root(request, session_id)
    terminal = await terminal_manager.restart(root.id, terminal_id)
    return {"terminal": terminal.as_dict()}


@router.delete(_PREFIX + "/{terminal_id}")
async def close_terminal(request: Request, session_id: str, terminal_id: str) -> dict:
    root = _root(request, session_id)
    await terminal_manager.close(root.id, terminal_id)
    return {"ok": True}


async def _send(ws: WebSocket, watcher: Watcher) -> None:
    while True:
        frame = await watcher.next()
        if frame["type"] == "close":
            await ws.close(code=_CLOSED)
            return
        await ws.send_json(frame)


async def _receive(ws: WebSocket, terminal: Terminal, watcher: Watcher, session_id: str) -> None:
    while True:
        message = await ws.receive()
        if message["type"] == "websocket.disconnect":
            return
        try:
            frame = json.loads(message.get("text") or "")
        except ValueError as error:
            raise TerminalError(400, "终端帧必须是 JSON 文本") from error
        if not isinstance(frame, dict):
            raise TerminalError(400, "无效的终端帧")
        # Close already owns the send side and will deliver exit before 4404.
        if terminal.closing:
            continue
        root = _root(ws, session_id)
        if root.id not in (terminal.root_session_id, terminal.handed_over_from):
            raise TerminalError(404, "终端不存在")
        match frame.get("type"):
            case "ping":
                watcher.notify({"type": "pong"})
            case "input" if isinstance(frame.get("data"), str):
                terminal_manager.write(terminal.root_session_id, terminal.id, frame["data"], controller="user")
            case "resize":
                cols, rows = frame.get("cols"), frame.get("rows")
                validate_size(cols, rows)
                terminal.resize(cols, rows)
            case _:
                raise TerminalError(400, "无效的终端帧")


@router.websocket("/ws/terminal/{terminal_id}")
async def terminal_ws(ws: WebSocket, terminal_id: str) -> None:
    # The WebSocket close code is visible to clients only after the upgrade.
    await ws.accept()
    session_id = ws.query_params.get("session_id", "")
    try:
        root = _root(ws, session_id)
        terminal = terminal_manager.get(root.id, terminal_id)
        try:
            since = int(ws.query_params["since"]) if "since" in ws.query_params else None
        except ValueError:
            since = None
        watcher = terminal.watch(since)
    except TerminalError:
        await ws.close(code=_CLOSED)
        return
    send = asyncio.create_task(_send(ws, watcher))
    receive = asyncio.create_task(_receive(ws, terminal, watcher, session_id))
    try:
        done, _ = await asyncio.wait({send, receive}, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    except WebSocketDisconnect:
        pass
    except TerminalError as error:
        send.cancel()
        await asyncio.gather(send, return_exceptions=True)
        await ws.close(code={404: _CLOSED, 400: 1003, 409: 1008}[error.status], reason=str(error))
    finally:
        terminal.watchers.discard(watcher)
        for task in (send, receive):
            task.cancel()
        with CancelScope(shield=True):
            await asyncio.gather(send, receive, return_exceptions=True)
