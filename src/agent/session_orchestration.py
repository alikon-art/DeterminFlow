"""Agent 会话层编排实现：start_session 的工作目录/worktree 解析、上限检查、回滚与首轮启动。"""
from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import src.config as config
from src.core.execution.resolver import (
    execution_environment_for_session,
    execution_environment_for_target,
)
from src.projects.worktree import WorktreeError, WorktreeInfo

if TYPE_CHECKING:
    from src.agent.session import AgentSession
    from src.agent.session_manager import SessionManager

logger = logging.getLogger(__name__)


def _find_project_id_for_path(folder: str | None) -> str | None:
    if not folder:
        return None
    try:
        target = str(Path(folder).resolve())
    except OSError:
        return None
    from src.projects.store import get_project_store

    try:
        projects = get_project_store().list()
    except Exception:
        return None
    for project in projects:
        try:
            if str(Path(project.path).resolve()) == target:
                return project.id
        except OSError:
            if project.path == target:
                return project.id
    return None


def _worktree_overlap_reason(worktree_root: Path, workspace_manager: Any) -> str | None:
    from src.core.workspace_manager import resolve_workspace_base_path

    base_dir = getattr(workspace_manager, "base_dir", None) if workspace_manager is not None else None
    if base_dir is None:
        base_dir = resolve_workspace_base_path()
    try:
        wt_abs = worktree_root.resolve()
        ws_abs = Path(base_dir).resolve()
    except OSError:
        return None
    if wt_abs == ws_abs or wt_abs.is_relative_to(ws_abs) or ws_abs.is_relative_to(wt_abs):
        return f"worktree 目录 ({wt_abs}) 与托管工作目录 ({ws_abs}) 重叠，无法创建 worktree 会话"
    return None


def _is_external_project_dir(folder: str | None, workspace_manager: Any) -> str | None:
    """当 manager 未显式挂载 WorkspaceManager 时，仍能按 resolve_workspace_base_path 判断目录是否为项目目录。"""
    if not folder:
        return None
    from src.core.workspace_manager import resolve_workspace_base_path

    base_dir = getattr(workspace_manager, "base_dir", None) if workspace_manager is not None else None
    if base_dir is None:
        base_dir = resolve_workspace_base_path()
    try:
        path = Path(folder).resolve()
        if not path.is_dir() or path.is_relative_to(Path(base_dir).resolve()):
            return None
    except OSError:
        return None
    return str(path)


async def _rollback_started_session(
    manager: "SessionManager",
    session_id: str,
    *,
    worktree_root: Path | None,
    worktree_created: bool,
) -> None:
    session = manager.sessions.get(session_id)
    if session is not None:
        try:
            await manager._delete_session_record(session_id, cancel_active=True)
            # _delete_session_record 已尝试清理 worktree；兜底再确保移除
            worktree_created = False
        except Exception:
            logger.warning("回滚未启动成功的会话 %s 失败", session_id, exc_info=True)
    if worktree_created and worktree_root is not None:
        try:
            if session is not None:
                environment = execution_environment_for_session(session)
            else:
                # 管理器里已经没有这个会话对象，回滚只能按会话编号在本机清理 worktree。
                environment = execution_environment_for_target(
                    "local", workspace_path=str(worktree_root),
                )
            await environment.remove_worktree(worktree_root, session_id)
        except Exception:
            logger.warning("回滚清理 worktree 失败: %s", session_id, exc_info=True)


def _resolve_originated_model_selection(
    caller: "AgentSession",
    *,
    agent_type: str | None,
    agent_def: Any,
    main_agent_def: Any,
    model: str | None,
    reasoning_effort: str | None,
) -> tuple[str | None, str | None, bool]:
    """按优先级解析 start_session 的模型与思考强度。

    优先级：显式 model > 显式 agent_type 自带的 model > caller 当前的 model_id
    （若未显式给 reasoning_effort，一并继承 caller 的显式 reasoning_effort）> 主代理定义默认值。
    """
    if model is not None:
        return model, reasoning_effort, False
    if agent_type is not None and agent_def is not None and agent_def.model:
        return agent_def.model, reasoning_effort, True
    caller_model = getattr(caller, "model_id", None)
    if isinstance(caller_model, str) and caller_model.strip():
        resolved_effort = reasoning_effort
        if resolved_effort is None:
            caller_params = getattr(caller, "model_params", None)
            if isinstance(caller_params, dict):
                raw_effort = caller_params.get("reasoning_effort")
                if isinstance(raw_effort, str) and raw_effort.strip():
                    resolved_effort = raw_effort.strip()
        return caller_model.strip(), resolved_effort, False
    fallback_model = (
        main_agent_def.model
        if main_agent_def is not None and main_agent_def.model
        else None
    )
    use_agent_def_model = (
        agent_def is not None
        and agent_def.model is not None
        and agent_def.model == fallback_model
    )
    return fallback_model, reasoning_effort, use_agent_def_model


async def validate_originated_session_request(
    manager: "SessionManager",
    *,
    caller_session_id: str,
    title: str,
    prompt: str,
    agent_type: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
    workspace: str = "shared",
    check_limits: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """校验发起独立侧栏会话的参数、权限、模型与工作目录（不产生副作用）。

    供 start_originated_session（check_limits=True）与 own_initiative 提建议（check_limits=False）共用。
    返回 (error_dict, validated_info)；校验通过时 error_dict 为 None。
    """
    from src.agent.definition import get_agent_definition, unknown_agent_type_error
    from src.session_runtime.availability import registry_for_manager, validate_runtime_model_selection

    cleaned_title = (title or "").strip()
    cleaned_prompt = (prompt or "").strip()
    if not cleaned_title:
        return {"success": False, "code": "invalid_title", "message": "title 不能为空"}, None
    if not cleaned_prompt:
        return {"success": False, "code": "invalid_prompt", "message": "prompt 不能为空"}, None
    if workspace not in {"shared", "worktree"}:
        return {
            "success": False,
            "code": "invalid_workspace_mode",
            "message": f"不支持的 workspace 模式: {workspace!r}",
        }, None

    caller: "AgentSession | None" = manager.sessions.get(caller_session_id)
    if caller is None:
        return {
            "success": False,
            "code": "session_not_found",
            "message": f"未找到调用方会话 {caller_session_id}",
        }, None

    # 1. 层级上限与并发上限检查（提建议时不检查，真正开始时检查）
    caller_depth = int(getattr(caller, "origin_depth", 0) or 0)
    next_depth = caller_depth + 1
    if check_limits:
        if next_depth > config.START_SESSION_MAX_DEPTH:
            return {
                "success": False,
                "code": "origin_depth_exceeded",
                "message": (
                    f"已达到发起会话层级上限（当前层级 {caller_depth}，上限 {config.START_SESSION_MAX_DEPTH}），"
                    "不能继续发起新会话"
                ),
            }, None

        active_children = sum(
            1
            for candidate in manager.sessions.values()
            if getattr(candidate, "origin_session_id", None) == caller_session_id
            and manager._is_session_executing(candidate)
        )
        if active_children >= config.START_SESSION_MAX_CONCURRENT_CHILDREN:
            return {
                "success": False,
                "code": "origin_concurrency_exceeded",
                "message": (
                    f"同一会话直接发起且正在执行的会话已达上限 ({config.START_SESSION_MAX_CONCURRENT_CHILDREN})，"
                    "请等待现有会话完成本轮或先停止后再发起"
                ),
            }, None

    # 2. agent_type、model、reasoning_effort 校验
    manager._refresh_agent_definitions_for_new_session()
    effective_agent_type = agent_type if agent_type is not None else "main"
    if agent_type is not None:
        agent_err = unknown_agent_type_error(agent_type, sub_session=False)
        if agent_err:
            return {"success": False, "code": "unknown_agent_type", "message": agent_err}, None
    agent_def = get_agent_definition(effective_agent_type)
    main_agent_def = agent_def if effective_agent_type == "main" else get_agent_definition("main")
    resolved_model, resolved_reasoning_effort, use_agent_def_model = _resolve_originated_model_selection(
        caller,
        agent_type=agent_type,
        agent_def=agent_def,
        main_agent_def=main_agent_def,
        model=model,
        reasoning_effort=reasoning_effort,
    )
    validation_model = resolved_model
    if model is None and isinstance(validation_model, str) and ":" not in validation_model:
        from src.core.llm_client import _resolve_model_override
        from src.core.model_manager import get_model_manager

        try:
            validation_model = _resolve_model_override(validation_model, get_model_manager())
        except ValueError:
            pass
    validation_error, _ = validate_runtime_model_selection(
        validation_model,
        resolved_reasoning_effort,
        fallback_model_id=validation_model,
        registry=registry_for_manager(manager),
    )
    if validation_error is not None:
        return {**validation_error, "session_id": ""}, None

    # 3. 工作目录与 worktree 可用性解析（不创建物理 worktree）
    worktree_root = config.DATA_DIR / "worktrees"
    target_workspace_path: str | None = None
    target_project_id: str | None = None
    repo_path: str | None = None
    base_commit: str | None = None

    caller_ws = getattr(caller, "workspace_path", None)
    caller_worktree = (
        getattr(caller, "worktree", None)
        if getattr(caller, "workspace_mode", None) == "worktree"
        else None
    )

    if workspace == "shared":
        if isinstance(caller_worktree, dict) and caller_worktree.get("repo_path"):
            repo_dir = caller_worktree["repo_path"]
            target_workspace_path = repo_dir if Path(repo_dir).is_dir() else None
            target_project_id = getattr(caller, "project_id", None) or _find_project_id_for_path(repo_dir)
        else:
            project_dir = (
                manager._project_workspace_of(caller_session_id)
                or _is_external_project_dir(caller_ws, getattr(manager, "_workspace_manager", None))
            )
            matched_project_id = getattr(caller, "project_id", None) or _find_project_id_for_path(caller_ws)
            if project_dir:
                target_workspace_path = project_dir
                target_project_id = matched_project_id
            elif matched_project_id and caller_ws and Path(caller_ws).is_dir():
                target_workspace_path = str(Path(caller_ws).resolve())
                target_project_id = matched_project_id
            else:
                target_workspace_path = None
                target_project_id = None
    else:
        overlap = _worktree_overlap_reason(worktree_root, getattr(manager, "_workspace_manager", None))
        if overlap is not None:
            return {"success": False, "code": "worktree_overlap", "message": overlap}, None
        if not caller_ws or not Path(caller_ws).is_dir():
            return {
                "success": False,
                "code": "worktree_unavailable",
                "message": "当前会话没有可用的 Git 项目目录，不能创建 worktree",
            }, None
        if caller_worktree is None and _is_external_project_dir(
            caller_ws, getattr(manager, "_workspace_manager", None)
        ) is None:
            return {
                "success": False,
                "code": "worktree_unavailable",
                "message": "当前会话未绑定项目目录，不能创建 worktree",
            }, None
        repo_candidate = (
            caller_worktree["repo_path"]
            if isinstance(caller_worktree, dict) and caller_worktree.get("repo_path")
            else caller_ws
        )
        environment = execution_environment_for_session(caller)
        repo_path = await environment.git_main_repository(repo_candidate)
        if repo_path is None:
            return {
                "success": False,
                "code": "worktree_unavailable",
                "message": "当前工作目录不是可用的 Git 仓库，不能创建 worktree",
            }, None
        try:
            base_commit = await environment.git_head_commit(caller_ws)
        except WorktreeError as error:
            return {"success": False, "code": "worktree_create_failed", "message": str(error)}, None
        target_project_id = getattr(caller, "project_id", None) or _find_project_id_for_path(repo_path)

    return None, {
        "cleaned_title": cleaned_title,
        "cleaned_prompt": cleaned_prompt,
        "caller": caller,
        "next_depth": next_depth,
        "effective_agent_type": effective_agent_type,
        "effective_model": None if use_agent_def_model else validation_model,
        "effective_reasoning_effort": resolved_reasoning_effort,
        "worktree_root": worktree_root,
        "target_workspace_path": target_workspace_path,
        "target_project_id": target_project_id,
        "repo_path": repo_path,
        "base_commit": base_commit,
    }


async def start_originated_session(
    manager: "SessionManager",
    *,
    caller_session_id: str,
    title: str,
    prompt: str,
    agent_type: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
    workspace: str = "shared",
    branch_hint: str | None = None,
) -> dict[str, Any]:
    """发起一个新的独立侧栏主会话并自动开始首轮（方案 3.2、3.6、3.7）。"""
    validation_err, validated = await validate_originated_session_request(
        manager,
        caller_session_id=caller_session_id,
        title=title,
        prompt=prompt,
        agent_type=agent_type,
        model=model,
        reasoning_effort=reasoning_effort,
        workspace=workspace,
        check_limits=True,
    )
    if validation_err is not None or validated is None:
        return validation_err or {"success": False, "code": "validation_failed", "message": "校验失败"}

    cleaned_title = validated["cleaned_title"]
    cleaned_prompt = validated["cleaned_prompt"]
    next_depth = validated["next_depth"]
    effective_agent_type = validated["effective_agent_type"]
    worktree_root: Path = validated["worktree_root"]
    target_workspace_path: str | None = validated["target_workspace_path"]
    target_project_id: str | None = validated["target_project_id"]

    new_session_id = uuid.uuid4().hex[:8]
    worktree_info: WorktreeInfo | None = None
    worktree_dict: dict[str, str] | None = None

    if workspace == "worktree":
        try:
            environment = execution_environment_for_session(validated["caller"])
            worktree_info = await environment.create_worktree(
                validated["repo_path"],
                worktree_root,
                new_session_id,
                validated["base_commit"],
                branch_hint,
            )
        except WorktreeError as error:
            return {"success": False, "code": "worktree_create_failed", "message": str(error)}
        target_workspace_path = worktree_info.path
        worktree_dict = {
            "path": worktree_info.path,
            "branch": worktree_info.branch,
            "base_commit": worktree_info.base_commit,
            "repo_path": worktree_info.repo_path,
        }

    # 5. 创建主会话并持久化；失败则彻底回滚 worktree 与会话
    try:
        created = await manager.create_main_session(
            agent_type=effective_agent_type,
            workspace_path=target_workspace_path,
            model_id=validated["effective_model"],
            reasoning_effort=validated["effective_reasoning_effort"],
            session_id=new_session_id,
            title=cleaned_title,
            project_id=target_project_id,
            origin_session_id=caller_session_id,
            origin_depth=next_depth,
            workspace_mode=workspace,
            worktree=worktree_dict,
            clean_consumer_context=True,
        )
        if not created.get("success"):
            await _rollback_started_session(
                manager,
                new_session_id,
                worktree_root=worktree_root,
                worktree_created=worktree_info is not None,
            )
            return created

        new_session = manager.sessions.get(new_session_id)
        if new_session is None:
            await _rollback_started_session(
                manager,
                new_session_id,
                worktree_root=worktree_root,
                worktree_created=worktree_info is not None,
            )
            return {"success": False, "session_id": "", "message": "新会话创建后未能注册"}

        await new_session.async_save(force=True, strict=True)
        manager._session_catalog.upsert_session(new_session)

        # 6. 通过 route_message 入队首条消息（自动标记来源为发起方，在新会话独立上下文消费）
        routed = await manager.route_message(
            from_session_id=caller_session_id,
            to_session_id=new_session.session_id,
            content=cleaned_prompt,
        )
        if not routed.get("success"):
            await _rollback_started_session(
                manager,
                new_session.session_id,
                worktree_root=worktree_root,
                worktree_created=worktree_info is not None,
            )
            return {
                "success": False,
                "session_id": "",
                "code": routed.get("code", "first_turn_failed"),
                "message": routed.get("message", "新会话首轮消息投递失败"),
            }

        from src.agent.definition import get_agent_definition
        from src.agent.session_creation_facts import (
            originated_model_source,
            rewritten_reasoning_effort,
            session_creation_fields,
        )
        caller = validated["caller"]
        agent_def = get_agent_definition(new_session.agent_type)
        stored_effort = (new_session.model_params or {}).get("reasoning_effort")
        result: dict[str, Any] = {
            "success": True,
            "workspace_mode": new_session.workspace_mode,
            "workspace_path": new_session.workspace_path,
            "message": f"已启动新会话 {new_session.session_id}（{new_session.display_title}）",
            **session_creation_fields(
                new_session,
                model_source=originated_model_source(
                    explicit_model=model,
                    agent_type=agent_type,
                    agent_def=agent_def,
                    caller=caller,
                ),
                requested_reasoning_effort=rewritten_reasoning_effort(reasoning_effort, stored_effort),
            ),
        }
        if new_session.workspace_mode == "worktree":
            result["git_branch"] = new_session.git_branch
        return result
    except Exception as error:
        logger.exception("start_session 创建或启动失败: caller=%s", caller_session_id)
        await _rollback_started_session(
            manager,
            new_session_id,
            worktree_root=worktree_root,
            worktree_created=worktree_info is not None,
        )
        return {"success": False, "session_id": "", "message": f"启动新会话失败: {error}"}
