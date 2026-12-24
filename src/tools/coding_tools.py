"""
Coding 工具直接实现 — 10 个核心编码工具在主进程中直接执行

从 coding_server.py 移植而来，不再通过 MCP 子进程调用。
execute_command 工具集成了 ApprovalManager 审批流程。
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from typing import Optional, Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

import src.config as config
from src.core.execution import (
    execution_environment_for,
    validate_and_resolve_path,
)
from src.core.process_groups import finish_cleanup

logger = logging.getLogger(__name__)


async def _run_io(func, *args, **kwargs):
    """在 I/O 线程池中执行同步函数，防止阻塞事件循环。

    coding 工具函数声明为 async 但内部做 sync I/O（open/os.walk/subprocess.run），
    必须包装到线程池执行，否则多个 Agent 并行调用时会阻塞事件循环导致死锁。
    """
    from src.core.tool_execution import managed_sync_enabled, run_managed_sync
    if managed_sync_enabled():
        from src.agent.session import _io_executor
        return await run_managed_sync(func, *args, executor=_io_executor, **kwargs)
    try:
        from src.agent.session import _io_executor
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_io_executor, func, *args, **kwargs)
    except (ImportError, RuntimeError):
        return await asyncio.to_thread(func, *args, **kwargs)

# coding 工具名称集合 —— 本模块是唯一 source of truth。
# registry.py 从此处导入，用于排除 MCP 同名工具。
CODING_TOOL_NAMES: set[str] = {
    "read_file", "write_to_file", "replace_in_file",
    "search_files", "search_file", "list_files", "list_code_definitions",
    "apply_diff", "execute_command", "ask_user",
}

# ═══════════════════════════════════════════════════════════════
# 辅助函数（从 coding_server.py 移植）
# ═══════════════════════════════════════════════════════════════


def _validate_and_resolve_path(
    workspace_path: str, relative_path: str
) -> tuple[bool, str, Any]:
    """验证路径并解析为安全绝对路径。

    Returns:
        (success, error_message, resolved_path)
    """
    return validate_and_resolve_path(
        workspace_path,
        relative_path,
        path_sandbox_enabled=config.CODING_PATH_SANDBOX_ENABLED,
    )


def _execution_environment():
    from src.session.context import get_session_context

    return execution_environment_for(get_session_context(), run_io=_run_io)


# ═══════════════════════════════════════════════════════════════
# 工具参数模型
# ═══════════════════════════════════════════════════════════════


class _ReadFileArgs(BaseModel):
    path: str = Field(description="文件路径（相对于 workspace）")
    offset: int = Field(default=0, description="起始行号（从 0 开始，0 表示文件开头）")
    limit: int = Field(default=0, description="读取行数（0 表示读取全部）")


class _WriteToFileArgs(BaseModel):
    path: str = Field(description="文件路径（相对于 workspace）")
    content: str = Field(description="文件内容")


class _ReplaceInFileArgs(BaseModel):
    path: str = Field(description="文件路径（相对于 workspace）")
    old_str: str = Field(description="要替换的旧文本（必须精确且唯一匹配）")
    new_str: str = Field(description="替换后的新文本")


class _SearchFilesArgs(BaseModel):
    path: str = Field(description="搜索根目录（相对于 workspace）")
    regex: str = Field(description="正则表达式模式")
    file_pattern: str = Field(default="", description="可选的文件名 glob 过滤（如 '*.py'）")


class _ListFilesArgs(BaseModel):
    path: str = Field(description="目录路径（相对于 workspace）")
    recursive: bool = Field(default=True, description="是否递归列出子目录，默认 True")


class _ListCodeDefinitionsArgs(BaseModel):
    path: str = Field(description="文件路径（相对于 workspace）")


class _ExecuteCommandArgs(BaseModel):
    command: str = Field(description="要执行的终端命令")
    cwd: str = Field(default="", description="工作目录（相对于 workspace，默认为 workspace 根目录）")


class _AskUserOption(BaseModel):
    label: str = Field(description="选项显示文字")
    description: str = Field(default="", description="选项补充说明（可选）")


class _AskUserArgs(BaseModel):
    question: str = Field(description="要向用户提出的问题")
    options: list[_AskUserOption] | None = Field(
        default=None,
        description="交互主会话必填：2-4 个选项，每项包含 label 和可选 description",
    )
    multi_select: bool = Field(
        default=False,
        description="是否允许用户多选，默认 False",
    )


class _ApplyDiffArgs(BaseModel):
    path: str = Field(description="文件路径（相对于 workspace）")
    diff: str = Field(description="SEARCH/REPLACE 块格式的 diff 内容。格式：<<<<<<< SEARCH\n原始代码\n=======\n新代码\n>>>>>>> REPLACE。支持多个块批量处理。")


class _SearchFileArgs(BaseModel):
    path: str = Field(description="搜索根目录（相对于 workspace）")
    pattern: str = Field(description="文件名 glob 模式（如 '*.py', '*Drawer*.tsx'）")
    recursive: bool = Field(default=True, description="是否递归搜索子目录，默认 True")
    caseSensitive: bool = Field(default=False, description="是否区分大小写，默认 False")


# ═══════════════════════════════════════════════════════════════
# 工具实现函数（模块级，无闭包依赖）
# ═══════════════════════════════════════════════════════════════

async def _read_file(path: str, offset: int = 0, limit: int = 0) -> str:
    """读取文件内容，支持行范围读取。"""
    return await _execution_environment().read_file(path, offset, limit)


async def _write_to_file(path: str, content: str) -> str:
    """创建或覆盖整个文件。"""
    return await _execution_environment().write_to_file(path, content)


async def _replace_in_file(path: str, old_str: str, new_str: str) -> str:
    """在文件中进行搜索替换编辑（精确字符串匹配）。"""
    return await _execution_environment().replace_in_file(path, old_str, new_str)


async def _search_files(
    path: str, regex: str, file_pattern: str = ""
) -> str:
    """在文件内容中进行正则搜索（自动尝试 ripgrep，不可用则降级为 Python）。"""
    return await _execution_environment().search_files(path, regex, file_pattern)


async def _list_files(path: str, recursive: bool = True) -> str:
    """列出目录结构。"""
    return await _execution_environment().list_files(path, recursive)


async def _list_code_definitions(path: str) -> str:
    """列出代码文件中的定义（函数、类、方法等）。"""
    return await _execution_environment().list_code_definitions(path)


def _command_cancelled() -> dict:
    return {"error": "命令执行已取消", "exit_code": -1}


async def authorize_command(
    command: str, *, workspace_path: str, display_directory: str, session_id: str,
    tool_name: str, approval_manager: Any, abort_requested: Callable[[], bool],
) -> dict | None:
    """Return the existing command failure payload, or None after authorization."""
    from src.core.workspace_guard import WorkspaceGuard

    # WorkspaceGuard 命令鉴权
    guard = WorkspaceGuard()
    guard_result = guard.validate_command(workspace_path, command)

    # 需要审批 → 走 ApprovalManager 流程
    if not guard_result.allowed and guard_result.needs_approval:
        if approval_manager is None:
            return {"error": f"命令需要审批但审批管理器不可用: {guard_result.reason}"}

        # 创建审批请求 → EventBus 推送 → 前端展示审批卡片
        req = approval_manager.request_approval(
            command=command,
            session_id=session_id,
            tool_name=tool_name,
            workspace=display_directory,
        )

        # 异步等待审批结果
        approval = asyncio.create_task(approval_manager.wait_for_approval(req.request_id))
        try:
            while not approval.done():
                await asyncio.wait({approval}, timeout=0.1)
                if abort_requested():
                    approval_manager.reject(req.request_id, reason="会话已取消")
                    await finish_cleanup(approval)
                    return _command_cancelled()
            result = approval.result()
        except asyncio.CancelledError:
            approval_manager.reject(req.request_id, reason="调用已取消")
            approval.cancel()
            await finish_cleanup(asyncio.gather(approval, return_exceptions=True))
            raise

        if result == "rejected":
            return {"error": f"命令审批被拒绝: {command}", "exit_code": -1}
        elif result == "timeout":
            return {"error": f"命令审批超时: {command}", "exit_code": -1}
        # result == "approved" → 标记为已授权，跳过后续拒绝检查
        guard_result.allowed = True

    # 直接拒绝（非审批场景，审批已通过的不会走到这里）
    if not guard_result.allowed:
        return {"error": f"命令被拒绝: {guard_result.reason}"}
    return None


async def _execute_command(
    command: str, cwd: str = "", approval_manager: Any = None
) -> str:
    """执行终端命令（含审批流）。"""
    # ══════════════════════════════════════════════════════
    # 命令鉴权（通过 WorkspaceGuard 调用主进程的审批管理器）
    # ══════════════════════════════════════════════════════
    from src.session.context import get_session_context

    ctx = get_session_context()
    workspace_path = ctx.get("workspace_path", "")
    session_id = ctx.get("session_id", "")
    def abort_requested():
        return bool(getattr(ctx.get("session"), "_abort_requested", False))

    def cancelled_result():
        return json.dumps(_command_cancelled(), ensure_ascii=False)

    if abort_requested():
        return cancelled_result()

    environment = execution_environment_for(ctx, run_io=_run_io)
    resolution = await environment.resolve_directory(cwd)
    if not resolution.ok:
        return json.dumps({"error": resolution.error}, ensure_ascii=False)

    rejection = await authorize_command(
        command, workspace_path=workspace_path, display_directory=resolution.directory,
        session_id=session_id, tool_name="execute_command",
        approval_manager=approval_manager, abort_requested=abort_requested,
    )
    if rejection is not None:
        return json.dumps(rejection, ensure_ascii=False)

    # ══════════════════════════════════════════════════════
    # 执行命令，管道读取与普通取消检查并行。
    # ══════════════════════════════════════════════════════
    timeout = config.CODING_CMD_TIMEOUT
    if abort_requested():
        return cancelled_result()
    result = await environment.run_shell(
        command,
        directory=resolution.directory,
        timeout=timeout,
        abort_requested=abort_requested,
    )
    if result.aborted:
        return cancelled_result()
    if result.timed_out:
        return json.dumps(
            {
                "error": f"命令执行超时 ({timeout}s): {command}",
                "exit_code": -1,
            },
            ensure_ascii=False,
        )
    if result.error is not None:
        return json.dumps(
            {
                "error": f"命令执行失败: {result.error}",
                "exit_code": -1,
            },
            ensure_ascii=False,
        )

    stdout_str = (
        result.stdout.decode("utf-8", errors="replace")
        if result.stdout
        else ""
    )
    stderr_str = (
        result.stderr.decode("utf-8", errors="replace")
        if result.stderr
        else ""
    )

    output = ""
    if stdout_str:
        output += stdout_str
    if stderr_str:
        if output:
            output += "\n--- stderr ---\n"
        output += stderr_str

    if len(output) > 10000:
        output = output[:10000] + "\n... (输出已截断)"

    return json.dumps(
        {
            "exit_code": result.exit_code,
            "output": output,
            "command": command,
        },
        ensure_ascii=False,
    )


def _normalize_ask_user_options(raw_options: Any) -> list[dict[str, str]] | None:
    """校验并规范化交互主会话的 ask_user 选项（2-4 个，每项须有非空 label）。"""
    if not isinstance(raw_options, list) or not (2 <= len(raw_options) <= 4):
        return None
    normalized: list[dict[str, str]] = []
    for item in raw_options:
        if isinstance(item, _AskUserOption):
            label = item.label
            desc = item.description
        elif isinstance(item, dict):
            label = item.get("label")
            desc = item.get("description", "")
        else:
            return None
        if not isinstance(label, str) or not label.strip():
            return None
        if desc is None:
            desc = ""
        if not isinstance(desc, str):
            return None
        normalized.append({"label": label.strip(), "description": desc.strip()})
    return normalized


async def _ask_user(
    question: str,
    options: list[Any] | None = None,
    multi_select: bool = False,
) -> str:
    """向用户提问等待确认。"""
    from src.agent.session_scope import is_interactive_delegated_sub, is_interactive_main
    from src.core.tool_envelope import tool_failure_content
    from src.core.user_input_manager import resolve_user_input_manager
    from src.session.context import get_session_context

    ctx = get_session_context()
    session = ctx.get("session")
    session_id = ctx.get("session_id", "")

    if is_interactive_delegated_sub(session):
        return tool_failure_content(
            "permission_denied",
            "interactive_sub_forbidden",
            "交互子代理不允许调用 ask_user",
            "stop",
        )

    if not is_interactive_main(session):
        return json.dumps(
            {
                "needs_user_input": True,
                "question": question,
                "session_id": session_id,
            },
            ensure_ascii=False,
        )

    cleaned_question = question.strip() if isinstance(question, str) else ""
    if not cleaned_question:
        return tool_failure_content(
            "invalid_argument",
            "invalid_question",
            "question 不能为空",
            "fix_arguments",
        )

    normalized_options = _normalize_ask_user_options(options)
    if normalized_options is None:
        return tool_failure_content(
            "invalid_argument",
            "invalid_options",
            "交互主会话调用 ask_user 时必须提供 2-4 个有效选项",
            "fix_arguments",
        )

    manager = resolve_user_input_manager(session)
    return await manager.request_and_wait(
        session,
        kind="question",
        question=cleaned_question,
        options=normalized_options,
        multi_select=bool(multi_select),
        call_id=str(ctx.get("tool_call_id") or ""),
    )


async def _apply_diff(path: str, diff: str) -> str:
    """使用 SEARCH/REPLACE 块格式对文件进行批量搜索替换编辑。"""
    return await _execution_environment().apply_diff(path, diff)


async def _search_file(
    path: str, pattern: str, recursive: bool = True, caseSensitive: bool = False
) -> str:
    """按文件名 glob 模式搜索文件。"""
    return await _execution_environment().search_file(path, pattern, recursive, caseSensitive)


# ═══════════════════════════════════════════════════════════════
# create_coding_tools_direct() — 工厂函数
# ═══════════════════════════════════════════════════════════════


def _dummy_sync(**kwargs) -> str:
    raise NotImplementedError("Coding 工具仅支持异步调用")


def create_coding_tools_direct(
    approval_manager: Any = None,
) -> list[StructuredTool]:
    """创建 10 个直接实现的 coding 工具（主进程内执行）。

    session_id 和 workspace_path 通过 get_session_context() 运行时获取。

    Args:
        approval_manager: ApprovalManager 实例（execute_command 审批使用，可为 None）

    Returns:
        LangChain StructuredTool 列表
    """
    if not config.CODING_TOOLS_ENABLED:
        logger.info("编码工具已禁用（CODING_TOOLS_ENABLED=false），返回空列表")
        return []

    # execute_command 需要闭包捕获 approval_manager
    async def _exec_cmd_wrapper(command: str, cwd: str = "") -> str:
        return await _execute_command(command, cwd, approval_manager)

    tools = [
        StructuredTool(
            name="read_file",
            description="读取文件内容。支持行范围读取。",
            args_schema=_ReadFileArgs,
            func=_dummy_sync,
            coroutine=_read_file,
        ),
        StructuredTool(
            name="write_to_file",
            description="创建或覆盖整个文件。",
            args_schema=_WriteToFileArgs,
            func=_dummy_sync,
            coroutine=_write_to_file,
        ),
        StructuredTool(
            name="replace_in_file",
            description="在文件中进行搜索替换编辑（精确字符串匹配）。",
            args_schema=_ReplaceInFileArgs,
            func=_dummy_sync,
            coroutine=_replace_in_file,
        ),
        StructuredTool(
            name="search_files",
            description="在文件内容中进行正则搜索（自动尝试 ripgrep，不可用则降级为 Python）。",
            args_schema=_SearchFilesArgs,
            func=_dummy_sync,
            coroutine=_search_files,
        ),
        StructuredTool(
            name="search_file",
            description="按文件名 glob 模式搜索文件（如 '*.py', 'test_*.ts'）。区别于 search_files（按内容搜索）。",
            args_schema=_SearchFileArgs,
            func=_dummy_sync,
            coroutine=_search_file,
        ),
        StructuredTool(
            name="list_files",
            description="列出目录结构。",
            args_schema=_ListFilesArgs,
            func=_dummy_sync,
            coroutine=_list_files,
        ),
        StructuredTool(
            name="list_code_definitions",
            description="列出代码文件中的定义（函数、类、方法等）。",
            args_schema=_ListCodeDefinitionsArgs,
            func=_dummy_sync,
            coroutine=_list_code_definitions,
        ),
        StructuredTool(
            name="apply_diff",
            description=(
                "使用 SEARCH/REPLACE 块格式对文件进行批量搜索替换编辑。\n"
                "格式: <<<<<<< SEARCH\\n原始代码\\n=======\\n新代码\\n>>>>>>> REPLACE\n"
                "支持多块批量处理，允许小范围空白偏差模糊匹配。\n"
                "比 replace_in_file 更灵活：单次可修改多处，支持删除（REPLACE 为空）。"
            ),
            args_schema=_ApplyDiffArgs,
            func=_dummy_sync,
            coroutine=_apply_diff,
        ),
        StructuredTool(
            name="execute_command",
            description=(
                "执行终端命令。命令的工作目录默认为 session 的 workspace 根目录。\n"
                "⚠️ 高风险命令需要用户审批确认后才能执行。"
            ),
            args_schema=_ExecuteCommandArgs,
            func=_dummy_sync,
            coroutine=_exec_cmd_wrapper,
        ),
        StructuredTool(
            name="ask_user",
            description="向用户提问等待确认。",
            args_schema=_AskUserArgs,
            func=_dummy_sync,
            coroutine=_ask_user,
        ),
    ]

    logger.info(f"已创建 {len(tools)} 个直接编码工具")
    return tools
