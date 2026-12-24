"""按已确定的会话身份组装委托运行时的宿主和工具桥。"""
from __future__ import annotations

import asyncio
import logging
from copy import deepcopy
from typing import Any

from src.cli_agent.capabilities import describe_runtime
from src.cli_agent.session_tokens import session_tokens
from src.cli_agent.tool_bridge_policy import bridged_tools, tool_prompt_lines
from src.extension_api import CliRuntimeError, SessionRuntimeInstance, SessionRuntimeStart, TERMINAL_TAKEOVER, TURN_INTERRUPT
from src.session_runtime.activation import assert_attachment_owner
from src.session_runtime.availability import check_attachment, check_saved_native_model, registry_for_manager
from src.session_runtime.availability import resolve_cli_target as resolve_cli_target
from src.session_runtime.errors import RuntimeUnavailableError
from src.session_runtime.host import SessionHost
from src.session_runtime.launch import launch_directory, publish_task_brief, remove_launch_directory, revoke_bridge_launch
from src.session_runtime.model_resolution import RUNTIME_NATIVE
from src.session_runtime.registry import SessionRuntimeRegistry

logger = logging.getLogger(__name__)


def _fallback_append_prompt(
    inner_prompt: str,
    template_vars: dict[str, str],
    *,
    session_type: str = "main",
) -> str:
    delegation_line = (
        "不要使用你自己的子代理或委派能力，委派统一调用 create_sub_session。\n"
        if session_type == "main"
        else "不要使用你自己的子代理或委派能力（CLI 自带的委派工具已关闭）。\n"
    )
    return (
        f"你正在 DeterminFlow 中作为会话 {template_vars['cli_session_id']} 运行，"
        f"Agent 类型 {template_vars['cli_agent_type']}：{template_vars['cli_agent_description']}。\n"
        f"身份：{template_vars['cli_role']}。工作目录：{template_vars['cli_worktree']}，只在其中修改文件。\n"
        f"与 DF 的交互只通过 determinflow 这个 MCP 下的工具：\n{template_vars['cli_tool_list']}\n"
        f"{delegation_line}"
        "任务完成或需要上级决定时调用 complete_task 或 send_message，然后结束本轮。\n"
        f"以下是本 Agent 的职责、Skill 与 Rule：\n{inner_prompt}"
    )


def build_append_prompt(builder: Any, session: Any, agent_def: Any, tools: list[Any]) -> str:
    """追加块 = 薄适配提示 + 该 Agent 原有的 DF 系统提示；会话期间静态。"""
    inner_prompt = session.system_prompt or ""
    session_type = "sub" if getattr(session, "session_type", None) == "sub" else "main"
    role = "Main" if session_type == "main" else f"Sub，父会话 {session.parent_id or '-'}"
    template_vars = {
        "cli_session_id": session.session_id,
        "cli_agent_type": session.agent_type,
        "cli_agent_description": str(getattr(agent_def, "description", "") or ""),
        "cli_role": role,
        "cli_worktree": session.workspace_path or "",
        "cli_tool_list": tool_prompt_lines(tools) or "（本会话没有可经桥使用的 DF 工具）",
    }
    if builder is not None and hasattr(builder, "build_cli_adapter"):
        return builder.build_cli_adapter(
            session.agent_type,
            session=session,
            agent_prompt=inner_prompt,
            template_vars=template_vars,
            session_type=session_type,
        )
    return _fallback_append_prompt(inner_prompt, template_vars, session_type=session_type)


async def attach_session_runtime(
    session_manager: Any,
    session: Any,
    *,
    agent_def: Any,
    runtime_kind: str,
    model_id: str,
    model_params: dict[str, Any] | None,
    tools: list[Any],
) -> SessionRuntimeInstance:
    """准备宿主与桥工具，再创建和挂接运行时；此时没有子进程。"""
    creating = session.runtime_kind == RUNTIME_NATIVE
    if creating:
        session.runtime_kind = runtime_kind
        session.model_id = model_id
        session.model_params = dict(model_params or {})
    previous_label = session.runtime_label
    previous_prompt = session.delegate_append_prompt
    host = runtime = None
    directory = None
    directory_existed = False
    previous_files = None
    try:
        runtime_registry = registry_for_manager(session_manager)
        entry, provider, model_name, worktree = check_attachment(session, runtime_registry, creating=creating)
        declaration = entry.declaration
        directory = launch_directory(session.session_id)
        directory_existed = directory.exists() or directory.is_symlink()
        if directory_existed and directory.is_dir() and not directory.is_symlink():
            previous_files = set(directory.iterdir())
        registry = getattr(getattr(session_manager, "_tool_assembler", None), "_registry", None)
        bridged = bridged_tools(tools, registry, session=session)
        builder = getattr(session_manager, "_prompt_builder", None)
        append_prompt = build_append_prompt(builder, session, agent_def, bridged)
        host = SessionHost(
            session, append_prompt=append_prompt, workspace_path=str(worktree), session_manager=session_manager,
            interruptible=TURN_INTERRUPT in declaration.capabilities,
            cli_provider=provider, runtime_registry=runtime_registry,
        )
        startup = SessionRuntimeStart(
            session_id=session.session_id,
            session_type=session.session_type,
            parent_id=session.parent_id,
            agent_type=session.agent_type,
            workspace_path=str(worktree),
            task_description=session.task_description,
            model_name=model_name,
            model_params=deepcopy(session.model_params),
            max_turns=getattr(agent_def, "max_turns", None),
            external_session_id=session.external_session_id,
            provider=dict(provider),
        )
        runtime = declaration.execution.create(host, startup)
        session.runtime_label = declaration.label
        async with publish_task_brief(session, worktree, str(getattr(agent_def, "description", "") or "")):
            # 先持久化本次实际追加的文本，再开放投递入口。
            if creating or previous_label != session.runtime_label or previous_prompt != append_prompt:
                from src.agent.session_final_save import final_runtime_save
                await final_runtime_save(session)
            host.check_provider()
            if not creating:
                assert_attachment_owner(session_manager, session)
            elif getattr(session_manager, "_runtime_shutting_down", False):
                raise RuntimeUnavailableError("会话管理器正在关闭")
            session.attach_delegate_runtime(runtime, host=host, tools=bridged, kind=session.runtime_kind)
    except (Exception, asyncio.CancelledError) as error:
        session.runtime_label = previous_label
        session.delegate_append_prompt = previous_prompt
        if host is not None:
            host.deactivate()
        else:
            session_tokens.revoke(session.session_id)
            if directory is not None and not directory.is_symlink():
                try:
                    revoke_bridge_launch(session.session_id, directory)
                except OSError:
                    logger.warning("清理未发布会话的桥令牌文件失败", exc_info=True)
        if runtime is not None:
            try:
                await runtime.close()
            except Exception:
                logger.exception("关闭未发布的会话运行时失败: %s", session.session_id)
        try:
            if creating:
                discard_unpublished_session(session)
            elif directory is not None and not directory.is_symlink():
                if not directory_existed:
                    remove_launch_directory(session.session_id)
                elif previous_files is not None:
                    # 保留旧会话的目录和既有文件，只移除本次构造新增的启动文件。
                    for path in set(directory.iterdir()) - previous_files:
                        path.unlink(missing_ok=True)
        except (OSError, ValueError):
            logger.exception("清理未发布的会话运行时失败: %s", session.session_id)
        # 保留新建入口已经承诺的结构化业务失败，例如订阅额度耗尽。
        if isinstance(error, (RuntimeUnavailableError, asyncio.CancelledError)) or (
            creating and isinstance(error, CliRuntimeError)
        ):
            raise
        raise RuntimeUnavailableError("会话运行时实例无法创建") from error
    logger.info(
        "会话 %s 已接入 %s 委托运行时: model=%s bridged_tools=%s",
        session.session_id, runtime_kind, model_id, len(bridged),
    )
    return runtime


def discard_unpublished_session(session: Any) -> None:
    """释放尚未发布会话的刷盘登记、启动目录和可能已保存的身份。"""
    from src.agent.session import SESSIONS_DIR, _persistence_manager
    from src.session_index.sync import remove_source

    _persistence_manager.unregister(session.session_id)
    path = SESSIONS_DIR / f"{session.session_id}.json"
    if path.exists():
        try:
            remove_source("session", path, data_dir=SESSIONS_DIR.parent)
        except OSError:
            logger.warning("清理未发布会话 %s 的文件失败", session.session_id, exc_info=True)
    try:
        remove_launch_directory(session.session_id)
    except OSError:
        logger.warning("清理未挂接会话 %s 的启动目录失败", session.session_id, exc_info=True)


def session_runtime_info(
    session: Any, *, registry: SessionRuntimeRegistry | None = None, include_takeover: bool = True,
) -> dict[str, Any]:
    """只检查当前可用性。列表可从目录元数据生成同样的描述。"""
    if registry is None:
        registry = registry_for_manager(getattr(session, "_checkpoint_manager", None))
    kind = getattr(session, "runtime_kind", RUNTIME_NATIVE)
    target = None
    reason = None
    try:
        if kind == RUNTIME_NATIVE:
            check_saved_native_model(session)
        else:
            target = check_attachment(session, registry)
    except RuntimeUnavailableError as error:
        reason = str(error)
    info = describe_runtime(kind, registry=registry, unavailable_reason=reason)
    if kind == RUNTIME_NATIVE and info["available"]:
        from src.agent.session_history import history_restriction

        restriction = history_restriction(session)
        for feature, action in (("rewind", "回退"), ("branching", "新式分叉"), ("queue", "跟进消息排队"), ("steer", "回合中追加消息")):
            info["capabilities"][feature] = restriction is None
            if restriction is None:
                info["unsupported_reasons"].pop(feature, None)
            else:
                info["unsupported_reasons"][feature] = f"{restriction}不支持{action}"
    if registry.unavailable_reason(kind):
        info["label"] = getattr(session, "runtime_label", None) or kind
    external_id = getattr(session, "external_session_id", None)
    host = getattr(session, "_delegate_host", None)
    info["external_session_id"] = external_id
    info["attached"] = host is not None
    info["connected"] = bool(host is not None and session.delegate_connected)
    info["takeover"] = None
    if target is not None and include_takeover and external_id:
        entry, provider, _, workspace = target
        execution = entry.declaration.execution
        if execution.takeover and TERMINAL_TAKEOVER in entry.declaration.capabilities:
            info["takeover"] = execution.takeover(external_id, str(workspace), provider)
    return info
