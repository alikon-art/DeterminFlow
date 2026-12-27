"""
会话管理器 - 统一管理多个 main session 和所有 sub sessions 的生命周期、消息路由和持久化

支持多 main 并存（如 chat main + workflow main），每个 main 拥有独立的 subtree。
所有会话共享统一的对话驱动（session.send_message），
主/子会话的区别仅在上层控制（工具集、通信工具、通知机制）。
"""
import asyncio
import logging
from collections import OrderedDict
from datetime import datetime, timezone
from weakref import WeakValueDictionary

from src.config import (
    MAX_SUB_SESSIONS,
    SESSION_CACHE_MAX_ENTRIES,
    SESSION_HISTORY_MAX_ENTRIES,
    SUB_AGENT_MAX_ROUNDS,
)
from src.agent.session import AgentSession
from src.agent.session_history import ForkHistory, record_high_water
from src.agent.session_catalog import SessionCatalog
from src.agent.session_errors import workflow_agent_failure_error
from src.agent.session_lifecycle import SessionLifecycleMixin
from src.agent.session_storage import SessionStorageMixin
from src.agent.session_meta import SessionMetaMixin
from src.agent.checkpoint_runtime import CheckpointRuntimeMixin
from src.agent.checkpoint_branch_runtime import CheckpointBranchRuntimeMixin
from src.agent.session_notification import NotificationBroadcaster
from src.agent.session_manager_prompts import SessionManagerPromptMixin
from src.agent.session_manager_workflow import SessionManagerWorkflowMixin
from src.agent.session_manager_routing import SessionManagerRoutingMixin
from src.core.change_broadcaster import ChangeBroadcaster
from langgraph.errors import GraphRecursionError

logger = logging.getLogger(__name__)


def _try_emit_event(event: dict):
    """尝试向事件总线发送事件（非阻塞，不影响核心逻辑）"""
    try:
        from src.web.event_bus import event_bus
        loop = asyncio.get_running_loop()
        loop.create_task(event_bus.emit_event(event))
    except RuntimeError:
        # 无运行中的事件循环（如清理线程），静默忽略
        logger.debug("无法发送事件：无运行中的事件循环")
    except Exception:
        logger.debug("事件推送失败", exc_info=True)


def _native_reasoning_overrides(model_id: str, effort: str, capabilities: dict) -> dict:
    """校验显式档位并生成会话参数覆盖。"""
    aliases = (capabilities.get("reasoning_control") or {}).get("aliases", {})
    effort = aliases.get(effort, effort)
    if effort not in capabilities["reasoning_efforts"]:
        raise ValueError(f"模型 {model_id} 不支持推理强度 {effort}")

    overrides = {"reasoning_effort": effort, "thinking_enabled": True}
    if capabilities.get("provider_type") == "qwen":
        # Null clears an inherited budget when merging model parameters.
        overrides["thinking_budget"] = None
    return overrides


class SessionManager(SessionManagerPromptMixin, SessionManagerWorkflowMixin,
                     SessionManagerRoutingMixin, CheckpointBranchRuntimeMixin,
                     CheckpointRuntimeMixin, SessionStorageMixin, SessionMetaMixin,
                     SessionLifecycleMixin):
    """多会话管理器。

    职责：
    - 会话生命周期管理（创建、注册、删除、终止）
    - 跨会话消息路由（route_message / send_message）
    - 通知队列管理
    - 会话持久化
    - Workspace 管理（编码工具集成）

    不再承担 Graph 执行和消息累积的职责，这些已下沉到 AgentSession。
    """

    @property
    def main_session_id(self) -> None:
        """Legacy compatibility field. Session selection lives with the caller."""
        return None

    def __init__(
        self,
        cold_cache_max_entries: int | None = None,
        history_max_entries: int | None = None,
    ):
        self.sessions: dict[str, AgentSession] = {}
        self._session_catalog = SessionCatalog()
        self._cold_session_lru: OrderedDict[str, None] = OrderedDict()
        self._runtime_attach_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._runtime_shutting_down = False
        self._storage_hold: set[str] = set()
        self._preserve_external_workflow_runtime = False
        self._cold_cache_max_entries = max(
            1,
            cold_cache_max_entries
            if cold_cache_max_entries is not None
            else SESSION_CACHE_MAX_ENTRIES,
        )
        self._history_max_entries = max(
            0,
            history_max_entries
            if history_max_entries is not None
            else SESSION_HISTORY_MAX_ENTRIES,
        )
        self.notification_queue: asyncio.Queue = asyncio.Queue()  # 兼容旧接口（已被 broadcaster 取代）
        self.notification_broadcaster: NotificationBroadcaster = NotificationBroadcaster()
        self._session_changes = ChangeBroadcaster()
        self._sub_tasks: dict[str, asyncio.Task] = {}
        self._historical_runtime_locks: dict[str, asyncio.Lock] = {}
        # Workspace 管理器（延迟初始化，在 web_server lifespan 中设置）
        self._workspace_manager = None
        # 审批管理器（延迟初始化，在 web_server lifespan 中设置）
        self._approval_manager = None
        # 用户输入请求管理器（默认自带实例，支持 web_server 注入共享实例）
        from src.core.user_input_manager import UserInputManager
        self._user_input_manager = UserInputManager(session_manager=self)
        # Workflow 管理器（延迟初始化，用于 workflow 工具注入）
        self._workflow_manager = None
        self._extension_manager = None
        self._agent_config_manager = None

    def inject_dependencies(
        self,
        workspace_manager=None,
        approval_manager=None,
        user_input_manager=None,
        mcp_client=None,
        workflow_manager=None,
        cron_scheduler=None,
        cron_job_manager=None,
        extension_manager=None,
        agent_config_manager=None,
    ):
        """注入延迟初始化的依赖项（由 web_server lifespan 调用）。"""
        if workspace_manager is not None:
            self._workspace_manager = workspace_manager
        if approval_manager is not None:
            self._approval_manager = approval_manager
        if user_input_manager is not None:
            self._user_input_manager = user_input_manager
            if hasattr(user_input_manager, "bind_session_manager"):
                user_input_manager.bind_session_manager(self)
        if mcp_client is not None:
            self._mcp_client = mcp_client
        if workflow_manager is not None:
            self._workflow_manager = workflow_manager
        if cron_scheduler is not None:
            self._cron_scheduler = cron_scheduler
        if cron_job_manager is not None:
            self._cron_job_manager = cron_job_manager
        if extension_manager is not None:
            self._extension_manager = extension_manager
        if agent_config_manager is not None:
            self._agent_config_manager = agent_config_manager

    @property
    def user_input_manager(self):
        """获取用户输入请求管理器。"""
        return self._user_input_manager

    @property
    def cron_scheduler(self):
        """获取定时任务调度器（可能为 None，依赖 inject_dependencies 初始化）"""
        return getattr(self, "_cron_scheduler", None)

    @property
    def cron_job_manager(self):
        """获取定时任务 JobManager（可能为 None，依赖 inject_dependencies 初始化）"""
        return getattr(self, "_cron_job_manager", None)

    # ============================================================
    # 会话注册与查询
    # ============================================================

    # ============================================================
    # Builder / Assembler 注入
    # ============================================================

    def set_builders(self, prompt_builder, tool_assembler):
        """注入 PromptBuilder 和 ToolAssembler 实例。"""
        self._prompt_builder = prompt_builder
        self._tool_assembler = tool_assembler

    async def create_main_session(
        self,
        llm_client=None,
        agent_type: str = "main",
        workspace_path: str | None = None,
        *,
        model_id: str | None = None,
        reasoning_effort: str | None = None,
        fork_history: ForkHistory | None = None,
        session_id: str | None = None,
        title: str | None = None,
        project_id: str | None = None,
        origin_session_id: str | None = None,
        origin_depth: int = 0,
        workspace_mode: str | None = None,
        worktree: dict[str, str] | None = None,
        clean_consumer_context: bool = False,
    ) -> dict:
        """创建新的主会话（用于前端主动创建新会话）。

        支持指定任意 agent_type（如 "main"、"subagent" 等），
        非 main 类型使用 subagent 路径构建提示词和工具集。

        多 main 并存：旧主会话不会被停止，新老 main 同时运行。
        通过 PromptBuilder + ToolAssembler 统一流程。
        """
        self._refresh_agent_definitions_for_new_session()
        from src.agent.definition import get_agent_definition

        agent_def = get_agent_definition(agent_type)

        # 每个新 Main 都按当前配置创建模型，避免复用服务启动时的旧 Provider。
        from src.core.llm_client import create_startup_llm
        from src.core.model_manager import get_model_manager
        from src.session_runtime.model_resolution import ModelRuntimeConfigurationError, resolve_runtime_kind

        if fork_history is not None:
            model = model_id
            model_params = fork_history.model_params
        else:
            model = model_id if model_id is not None else (agent_def.model if agent_def else None)
            model_params = agent_def.model_params if agent_def else None
        model_manager = get_model_manager() if model_id is not None or reasoning_effort is not None else None
        try:
            runtime_kind = resolve_runtime_kind(model, model_manager=model_manager)
        except ModelRuntimeConfigurationError as exc:
            return {"success": False, "session_id": "", "error": "invalid_model_configuration", "message": str(exc)}
        if model_id is not None and model_id not in model_manager.get_all_models():
            return {"success": False, "session_id": "", "message": f"模型未配置: {model_id}"}

        if fork_history is None and (model_id is not None or reasoning_effort is not None):
            # Null leaves effort to the chosen runtime's defaults and keeps that choice on restore.
            model_params = {**(model_params or {}), "reasoning_effort": reasoning_effort}
            if reasoning_effort is not None and runtime_kind == "native":
                from src.core.llm_client import _resolve_model_override

                try:
                    effective_model = _resolve_model_override(model, model_manager)
                    capabilities = model_manager.get_model_capabilities(effective_model)
                    model_params.update(_native_reasoning_overrides(effective_model, reasoning_effort, capabilities))
                except ValueError as exc:
                    return {"success": False, "session_id": "", "message": str(exc)}

        if runtime_kind != "native":
            rejection = self._reject_cli_runtime(
                session_type="main", runtime_scope="interactive", model_id=model, runtime_kind=runtime_kind,
            )
            if rejection is not None:
                return rejection
            llm_client = None
        else:
            llm_client = create_startup_llm(
                model_override=model,
                streaming=True,
                model_params=model_params,
            )

        # 1. 创建 session（自动生成 UUID）
        new_session = AgentSession(
            session_id=session_id,
            session_type="main",
            agent_type=agent_type,
            model_params=model_params,
            task_description=fork_history.title if fork_history is not None else "",
            runtime_scope="interactive" if fork_history is not None else None,
        )
        if isinstance(title, str) and title.strip():
            new_session.custom_title = title.strip()[:100]
        if isinstance(project_id, str) and project_id:
            new_session.project_id = project_id
        if isinstance(origin_session_id, str) and origin_session_id:
            new_session.origin_session_id = origin_session_id
        if isinstance(origin_depth, int) and not isinstance(origin_depth, bool) and origin_depth > 0:
            new_session.origin_depth = origin_depth
        if workspace_mode in {"shared", "worktree"}:
            new_session.workspace_mode = workspace_mode
        if isinstance(worktree, dict):
            from src.agent.session_catalog import normalize_worktree_data
            new_session.worktree = normalize_worktree_data(worktree)

        # 只记录用户或 Agent 明确选择的模型。null 表示调用时跟随当前默认模型，
        # 避免把 Provider 尚未确认时的临时回退固化给后续 Sub Session。
        new_session.model_id = model

        # 2. 分配 workspace（必须在 prompt 构建前，因为 session_meta 需要 workspace_path）
        # A project folder is used as is; otherwise the session gets its own managed folder.
        if workspace_path:
            new_session.workspace_path = workspace_path
        elif self._workspace_manager and fork_history is None:
            ws_path = self._workspace_manager.create_workspace(new_session.session_id)
            new_session.workspace_path = str(ws_path)

        # 加载 agent 定义并解析 prompt_template
        agent_def = get_agent_definition(agent_type)
        if agent_def is None:
            logger.warning(f"未知 agent_type: {agent_type}，回退到 default")
            from src.agent.definition import get_default_agent_definition
            agent_def = get_default_agent_definition()
        else:
            self._remember_new_session_max_turns(new_session, agent_def)
        prompt_template = agent_def.prompt_template if agent_def else "subagent"

        # 2. 收集可选扩展提供的 Prompt 上下文（仅 main 模板代理）
        extension_context = ""
        if prompt_template == "main":
            extension_context = await self._build_extension_prompt_context(agent_type, agent_def)

        # 3. 构建提示词（builder 内部根据 prompt_template 路由）
        builder = getattr(self, '_prompt_builder', None)
        if builder:
            if prompt_template == "main":
                new_session.system_prompt = builder.build(
                    agent_type,
                    session=new_session,
                    session_type="main",
                    is_workflow=False,
                    extension_context=extension_context,
                )
            else:
                combined_append = agent_def.system_prompt_template if agent_def else ""
                new_session.system_prompt = builder.build(
                    agent_type,
                    session=new_session,
                    session_type="main",
                    custom_append=combined_append,
                    is_workflow=False,
                )
        else:
            new_session.system_prompt = self._build_main_prompt_fallback(new_session)

        # 4. 原生会话沿用原注册时点，委托会话在挂接成功后发布。
        if runtime_kind == "native" and fork_history is None:
            self.register_main(new_session)

        # 5. 构建工具并初始化 Graph（assembler 内部根据 prompt_template 路由）
        assembler = getattr(self, '_tool_assembler', None)
        if assembler:
            if prompt_template == "main":
                tools = assembler.build(
                    agent_type,
                    session_type="main",
                    llm_client=llm_client,
                    agent_definition=agent_def,
                    session=new_session if runtime_kind == "native" else None,
                )
            else:
                tools = assembler.build(
                    agent_type,
                    session_type="main",
                    agent_definition=agent_def,
                    workspace_path=new_session.workspace_path or "",
                    session=new_session if runtime_kind == "native" else None,
                )
        else:
            tools = []

        # 6. Graph 初始化（CLI 委托运行时则挂接运行时，不编译原生 Graph）
        if runtime_kind != "native":
            from src.cli_agent.session_factory import attach_session_runtime
            from src.extension_api import CliRuntimeError
            from src.session_runtime.errors import session_runtime_failure

            try:
                await attach_session_runtime(
                    self, new_session, agent_def=agent_def, runtime_kind=runtime_kind, model_id=model,
                    model_params=model_params, tools=tools,
                )
            except CliRuntimeError as exc:
                return session_runtime_failure(exc, creating=True)
            self.register_main(new_session)
        else:
            new_session.setup_graph(llm=llm_client, tools=tools)
        if fork_history is not None:
            from src.agent.session_final_save import drain_disk_save
            from src.cli_agent.session_factory import discard_unpublished_session
            try:
                new_session.forked_from = fork_history.source
                new_session.record = fork_history.record
                new_session._msg_counter = record_high_water(new_session.record)
                new_session._restore_lc_from_record()
                new_session._sync_context_snapshot(force=True)
                await drain_disk_save(asyncio.create_task(new_session.async_save(force=True, strict=True)))
            except asyncio.CancelledError:
                discard_unpublished_session(new_session)
                raise
            except Exception as error:
                from src.agent.checkpoint_branches import branch_error
                discard_unpublished_session(new_session)
                raise branch_error("分叉会话保存失败", code="checkpoint_branch_create_failed", status_code=503) from error
            self.register_runtime_session(new_session)
        elif (
            new_session.project_id
            or new_session.origin_session_id
            or new_session.custom_title
            or new_session.workspace_mode
        ):
            await new_session.async_save(force=True)
            self._session_catalog.upsert_session(new_session)
        if clean_consumer_context:
            new_session.start_consumer(clean_context=True)
        else:
            new_session.start_consumer()

        logger.info(f"新主会话 {new_session.session_id} 已创建 (agent_type={agent_type})")
        _try_emit_event({
            "type": "session_update",
            "action": "created",
            "session_id": new_session.session_id,
            "session_type": "main",
            "agent_type": agent_type,
            "status": "completed"
        })

        return {
            "success": True,
            "session_id": new_session.session_id,
            "message": f"新主会话 {new_session.session_id} 已创建 (agent_type={agent_type})"
        }

    async def update_session_model(
        self,
        session_id: str,
        *,
        model_id: str,
        reasoning_effort: str | None,
    ) -> dict:
        """更新交互 Main 的会话级模型并重编译 Graph。"""
        session = self.get_session(session_id)
        if session is None:
            return {"success": False, "message": f"未找到会话 {session_id}"}
        from src.session_runtime.availability import operation_failure
        failure = operation_failure(session, "CLI 会话尚未挂接，无法切换模型")
        if failure is not None:
            return failure
        if session.session_type != "main" or session.runtime_scope != "interactive":
            return {"success": False, "message": "仅支持切换交互 Main 会话的模型"}

        from src.core.llm_client import create_startup_llm
        from src.core.model_manager import get_model_manager
        from src.session_runtime.model_resolution import ModelRuntimeConfigurationError, resolve_runtime_kind

        model_manager = get_model_manager()
        try:
            runtime_kind = resolve_runtime_kind(model_id, model_manager=model_manager)
        except ModelRuntimeConfigurationError as exc:
            return {"success": False, "error": "invalid_model_configuration", "message": str(exc)}
        if model_id not in model_manager.get_all_models():
            return {"success": False, "message": f"模型未配置: {model_id}"}
        if session.runtime_kind != "native" or runtime_kind != "native":
            return {"success": False, "message": "CLI 委托运行时与原生运行时之间不能切换模型，请新建会话"}
        reasoning_overrides = {}
        if reasoning_effort is not None:
            capabilities = model_manager.get_model_capabilities(model_id)
            try:
                reasoning_overrides = _native_reasoning_overrides(model_id, reasoning_effort, capabilities)
            except ValueError as exc:
                return {"success": False, "message": str(exc)}
            reasoning_effort = reasoning_overrides["reasoning_effort"]

        async with session._invocation_lock_scope():
            if session.invocation_active:
                return {"success": False, "message": "会话正在生成中，请稍后切换模型"}

            model_params = dict(session.model_params)
            if reasoning_effort is None:
                model_params.pop("reasoning_effort", None)
            else:
                model_params.update(reasoning_overrides)

            llm = create_startup_llm(
                model_override=model_id,
                streaming=True,
                model_params=model_params,
            )

            agent_config_manager = self._agent_config_manager
            if agent_config_manager is not None:
                current_main = agent_config_manager.get_agent_config("main") or {}
                synced_model_params = dict(current_main.get("model_params") or {})
                synced_model_params.update(model_params)
                if reasoning_effort is None:
                    synced_model_params.pop("reasoning_effort", None)
                if not agent_config_manager.update_agent("main", {
                    "model": model_id,
                    "model_params": synced_model_params,
                }):
                    return {"success": False, "message": "同步 Main 模型覆盖失败"}

            session.setup_graph(llm=llm, tools=session.tools)
            session.model_id = model_id
            session.model_params = model_params
            session.updated_at = datetime.now(timezone.utc).isoformat()
            await session.async_save()

        _try_emit_event({
            "type": "session_update",
            "action": "model_changed",
            "session_id": session_id,
            "model_id": model_id,
            "reasoning_effort": reasoning_effort,
        })
        return {
            "success": True,
            "message": "会话模型已更新",
            "model_id": model_id,
            "model_params": model_params,
        }

    async def create_sub_session(self, task_description: str, custom_prompt: str = "",
                                  llm_client=None, agent_type: str = "subagent", model_override: str | None = None,
                                  title: str | None = None,
                                  reasoning_effort: str | None = None,
                                  validate_model_override: bool = False,
                                  workspace_path: str | None = None, is_workflow_node: bool = False,
                                  on_node_complete=None, parent_id: str | None = None,
                                  workflow_id: str | None = None,
                                  task_id: str | None = None,
                                  upstream_summary: str = "",
                                  node_id: str = "",
                                  auto_flow: bool = False,
                                  enable_complete_node_task: bool = True,
                                  disable_compression: bool = False,
                                  on_auto_complete=None,
                                  template_vars: dict[str, str] | None = None,
                                  on_reject_upstream=None,
                                  input_snapshot: dict | None = None,
                                  moderation_recovery: dict | None = None,
                                  resume_session_id: str | None = None,
                                  checkpoint_kind: str | None = None,
                                  checkpoint_source_job_id: str | None = None,
                                  checkpoint_source_job_state: dict | None = None,
                                  checkpoint_recipient: dict | None = None) -> dict:
        from src.agent.session_checkpoint import checkpoint_preflight, CHECKPOINT_KINDS
        if checkpoint_kind is not None and checkpoint_kind not in CHECKPOINT_KINDS:
            raise ValueError("未知的会话检查点类型")
        await checkpoint_preflight(kind="workflow" if is_workflow_node or workflow_id else checkpoint_kind)
        active_count = self.get_active_sub_count()
        if active_count >= MAX_SUB_SESSIONS:
            return {"success": False, "session_id": "", "message": f"已达到最大并发 sub session 数量 ({MAX_SUB_SESSIONS})"}

        self._refresh_agent_definitions_for_new_session()
        from src.agent.definition import get_agent_definition, get_default_agent_definition
        agent_def = get_agent_definition(agent_type)
        if agent_def is None:
            logger.warning(f"未知 agent_type: {agent_type}，回退到默认子智能体")
            agent_def = get_default_agent_definition()
        if agent_def is None:
            return {"success": False, "session_id": "", "error": "default_agent_unavailable",
                    "message": "默认子智能体未配置（subagent 或 default）"}
        if not resume_session_id:
            agent_type = agent_def.agent_type

        # 显式模型/思考档位校验（与 /api/models/all 同源）
        reasoning_overrides: dict = {}
        if not resume_session_id and (validate_model_override or reasoning_effort is not None):
            from src.session_runtime.availability import registry_for_manager, validate_runtime_model_selection
            validation_error, reasoning_overrides = validate_runtime_model_selection(
                model_override,
                reasoning_effort,
                fallback_model_id=self._resolve_sub_model(None, agent_def, parent_id),
                registry=registry_for_manager(self),
            )
            if validation_error is not None:
                return {**validation_error, "session_id": ""}

        # CLI 委托运行时资格门禁：在创建会话与 workspace 之前 fail-closed。
        from src.session_runtime.model_resolution import ModelRuntimeConfigurationError, resolve_runtime_kind
        planned_model = None
        if not resume_session_id:
            planned_model = self._resolve_sub_model(model_override, agent_def, parent_id)
        try:
            runtime_kind = resolve_runtime_kind(planned_model)
        except ModelRuntimeConfigurationError as exc:
            return {"success": False, "session_id": "", "error": "invalid_model_configuration", "message": str(exc)}
        if runtime_kind != "native":
            rejection = self._reject_cli_runtime(
                session_type="sub", runtime_scope="workflow" if (is_workflow_node or workflow_id) else "interactive",
                model_id=planned_model, runtime_kind=runtime_kind,
                is_workflow_node=is_workflow_node, checkpoint_kind=checkpoint_kind,
            )
            if rejection is not None:
                return rejection

        # 构建 custom_append（合并 agent 模板 + 调用方自定义）
        combined_append = ""
        if agent_def.system_prompt_template:
            combined_append += agent_def.system_prompt_template
        if custom_prompt:
            if combined_append:
                combined_append += "\n\n"
            combined_append += custom_prompt

        # 1. 创建 session
        session = self.get_session(resume_session_id) if resume_session_id else None
        if resume_session_id:
            if session is None or not session.session_checkpoint:
                return {"success": False, "message": "原会话检查点不存在"}
            if (session.workflow_id, session.task_id, session.node_id) != (workflow_id, task_id, node_id):
                return {"success": False, "message": "检查点会话与所属节点不匹配"}
            if session.invocation_active:
                return {"success": False, "message": "检查点会话正在执行"}
            snapshot = await session.refresh_checkpoint_projection()
            from src.agent.checkpoint_turns import native_turn_complete
            if snapshot is None or (not snapshot.next and not native_turn_complete(session, snapshot)):
                return {"success": False, "error": "checkpoint_resume_required", "session_id": session.session_id,
                        "message": "原会话仍在等待工具结果或审批，不能重交完成结果"}
        session = session or AgentSession(
            session_type="sub", parent_id=parent_id,
            task_description=task_description, system_prompt="",  # prompt 由 builder 后续设置
            agent_type=agent_type, workflow_id=workflow_id, task_id=task_id,
        )
        if not resume_session_id and isinstance(title, str):
            cleaned_title = title.strip()
            if cleaned_title:
                session.custom_title = cleaned_title[:100]
        if checkpoint_kind is not None:
            session._checkpoint_kind = checkpoint_kind
        if checkpoint_source_job_id:
            from src.agent.session_checkpoint import checkpoint_enabled
            from uuid import uuid4
            if checkpoint_kind != "cron":
                raise ValueError("Cron 来源引用只能用于定时任务入口")
            if checkpoint_enabled(session):
                session._checkpoint_cron_source = {"job_id": checkpoint_source_job_id,
                    "session_id": session.session_id, "settled": False, **(checkpoint_source_job_state or {})}
        self._remember_new_session_max_turns(session, agent_def)
        session.node_id = node_id
        if checkpoint_recipient is None:
            checkpoint_recipient = ({"kind": "workflow", "workflow_id": workflow_id or "", "task_id": task_id or "",
                                     "node_id": node_id, "attempt_count": 0, "rejection_count": 0}
                                    if is_workflow_node else {"kind": "cron", "job_id": checkpoint_source_job_id}
                                    if checkpoint_kind == "cron" else {"kind": "session"})
        session._auto_flow = auto_flow
        session._on_auto_complete = on_auto_complete

        # workflow 实时推送：注册 _on_record_append 回调
        if is_workflow_node and workflow_id and node_id:
            async def _push_wf_message(msg_entry: dict):
                from src.web.event_bus import event_bus
                await event_bus.emit_event({
                    "type": "wf_node_message",
                    "workflow_id": workflow_id,
                    "node_id": node_id,
                    "session_id": session.session_id,
                    "message": msg_entry,
                })
            session._on_record_append = _push_wf_message

        # 2. 分配 workspace（必须在 prompt 构建前，因为 session_meta 需要 workspace_path）
        inherited = None if workspace_path else self._project_workspace_of(parent_id)
        if workspace_path:
            session.workspace_path = workspace_path
            logger.info(f"Sub session {session.session_id} workspace (workflow): {workspace_path}")
        elif inherited:
            session.workspace_path = inherited
            logger.info(f"Sub session {session.session_id} workspace (parent project): {inherited}")
        elif self._workspace_manager:
            ws_path = self._workspace_manager.create_workspace(session.session_id)
            session.workspace_path = str(ws_path)
            logger.info(f"Sub session {session.session_id} workspace: {ws_path}")

        if runtime_kind == "native":
            self.register_runtime_session(session)

        # 解析 prompt_template 用于路由
        prompt_template = agent_def.prompt_template if agent_def else "subagent"

        # 3. 构建提示词（含 session_meta，由 builder 内部根据 prompt_template 路由）
        builder = getattr(self, '_prompt_builder', None)
        if builder:
            if prompt_template == "compressor":
                full_prompt = builder.build(agent_type, session_type="sub")
            else:
                full_prompt = builder.build(
                    agent_type,
                    session=session,
                    session_type="sub",
                    custom_append=combined_append,
                    is_workflow=is_workflow_node,
                    upstream_summary=upstream_summary,
                    template_vars=template_vars,
                )
        else:
            full_prompt = self._build_sub_prompt_fallback(
                session, agent_def, agent_type, combined_append,
                is_workflow_node, upstream_summary,
            )
        if not resume_session_id:
            session.system_prompt = full_prompt

        # 4. 存储 on_node_complete 和 on_reject_upstream（_invoke_graph 通过 set_session_context 注入）
        session._on_node_complete = on_node_complete
        session._on_reject_upstream = on_reject_upstream

        # 5. 构建工具（assembler 内部根据 prompt_template 路由）
        assembler = getattr(self, '_tool_assembler', None)
        if prompt_template == "compressor":
            sub_tools = []
        elif assembler:
            from src.agent.session_scope import is_interactive_delegated_sub
            sub_tools = assembler.build(
                agent_type,
                session_type="sub",
                interactive_sub=is_interactive_delegated_sub(session) and not is_workflow_node,
                is_workflow_node=is_workflow_node,
                agent_definition=agent_def,
                workspace_path=session.workspace_path or "",
                enable_complete_node_task=enable_complete_node_task,
                enable_reject_upstream=on_reject_upstream is not None,
                session=session if runtime_kind == "native" else None,
            )
        else:
            sub_tools = []

        # 6. Graph 初始化
        max_rounds = agent_def.max_turns if agent_def else SUB_AGENT_MAX_ROUNDS
        from src.core.llm_client import create_llm
        final_model = planned_model
        if resume_session_id:
            final_model = session.model_id
        from src.agent.session_creation_facts import (
            apply_inherited_thinking,
            classify_stored_sub_model,
            rewritten_reasoning_effort,
            sub_model_source,
        )
        parent_session = self.sessions.get(parent_id) if parent_id else None
        requested_alias = None
        if resume_session_id:
            model_source = classify_stored_sub_model(session, agent_def, parent_session)
        else:
            model_source = sub_model_source(model_override, agent_def, parent_session)
        agent_params = dict(session.model_params) if resume_session_id else (dict(agent_def.model_params or {}) if agent_def else {})
        if not resume_session_id:
            apply_inherited_thinking(agent_params, parent_session, model_source)
        if reasoning_overrides:
            agent_params.update(reasoning_overrides)
            requested_alias = rewritten_reasoning_effort(
                reasoning_effort, reasoning_overrides.get("reasoning_effort"),
            )
        request_fingerprint = None
        if is_workflow_node:
            from src.workflow.request_fingerprint import (
                build_workflow_llm_request_fingerprint,
            )
            request_fingerprint = build_workflow_llm_request_fingerprint(
                workflow_id=workflow_id,
                task_id=task_id,
                node_id=node_id,
                model=final_model,
                agent_type=agent_type,
                input_snapshot=input_snapshot,
                model_params=agent_params,
            )
        create_llm_kwargs = {
            "model_override": final_model,
            "streaming": True,
            "model_params": agent_params,
        }
        if request_fingerprint:
            create_llm_kwargs["request_fingerprint"] = request_fingerprint
            if moderation_recovery:
                create_llm_kwargs["moderation_recovery"] = moderation_recovery
        session.request_fingerprint = request_fingerprint
        session.disable_compression = disable_compression is True
        if runtime_kind != "native":
            from src.cli_agent.session_factory import attach_session_runtime
            from src.extension_api import CliRuntimeError
            from src.session_runtime.errors import session_runtime_failure

            try:
                await attach_session_runtime(
                    self, session, agent_def=agent_def, runtime_kind=runtime_kind, model_id=final_model,
                    model_params=agent_params, tools=sub_tools,
                )
            except CliRuntimeError as exc:
                return session_runtime_failure(exc, creating=True)
            self.register_runtime_session(session)
        else:
            sub_llm = create_llm(**create_llm_kwargs)
            session.model_id = final_model  # 记录模型标识到 session
            session.model_params = dict(agent_params or {})
            session.setup_graph(llm=sub_llm, tools=sub_tools)
        new_workflow_session = is_workflow_node and not resume_session_id
        if new_workflow_session:
            # The frozen identity/prompt must exist before this ID is returned
            # or its first input is scheduled. A failed save starts no consumer.
            await session.async_save(force=True, strict=True)
        session.start_consumer()
        if not new_workflow_session:
            await session.async_save()
        logger.info(f"Sub session {session.session_id} 已创建并预编译 Graph，agent_type={agent_type}")

        _try_emit_event({"type": "session_update", "action": "created", "session_id": session.session_id, "session_type": "sub", "task": session.display_title[:100], "status": "running"})

        # 异步发送首条消息（task_description 作为第一轮对话的 HumanMessage）
        async def _auto_first_message():
            completion_exception: BaseException | None = None
            try:
                event_callback = self._make_event_callback(session.session_id)
                if resume_session_id:
                    from src.workflow.checkpoint_recovery import restore_checkpoint_completion
                    snapshot = await session._checkpoint_snapshot()
                    from src.agent.checkpoint_turns import native_turn_complete
                    from src.agent.session_checkpoint import CheckpointResumeRequired
                    if snapshot is None:
                        raise RuntimeError("原会话检查点不存在")
                    if not snapshot.next and not native_turn_complete(session, snapshot):
                        raise CheckpointResumeRequired("原会话仍在等待工具结果或审批")
                    restore_checkpoint_completion(session)
                    if snapshot.next:
                        await session.resume_checkpoint(event_callback=event_callback)
                else:
                    from src.agent.session_held import first_task_input, is_restart_tracked_sub
                    if not is_workflow_node and is_restart_tracked_sub(session):
                        parent = self._route_node(session.parent_id)
                        session._first_task_input = first_task_input(
                            session, task_description, parent, self._route_title(parent) if parent else "",
                        )
                    try:
                        await session.send_message(
                            content=task_description,
                            event_callback=event_callback,
                            max_rounds=max_rounds,
                            checkpoint_recipient=checkpoint_recipient,
                        )
                    finally:
                        session._first_task_input = None
                _try_emit_event({"type": "session_update", "action": "status_changed", "session_id": session.session_id, "status": session.status})
            except asyncio.CancelledError as exc:
                from src.agent.session_turn_notice import notify_turn_stopped
                if session._abort_requested and not session.termination_requested:
                    session.status = "completed"
                    logger.info(f"Sub session {session.session_id} 本轮已中止，保留可续接状态")
                    await notify_turn_stopped(session)
                else:
                    session.status = "error"
                    completion_exception = exc
                    logger.info(f"Sub session {session.session_id} 被取消")
            except GraphRecursionError as exc:
                # 已在 session._invoke_graph 中记录上下文日志，此处只标记状态
                from src.agent.session_turn_notice import REASON_EXECUTION_LIMIT, notify_turn_failure
                session.status = "error"
                completion_exception = exc
                await notify_turn_failure(session, exc, reason=REASON_EXECUTION_LIMIT, code="execution_limit")
            except Exception as e:
                from src.agent.session_turn_notice import notify_turn_failure, notify_turn_stopped
                if session._abort_requested and not session.termination_requested:
                    session.status = "completed"
                    logger.info(f"Sub session {session.session_id} 本轮已中止（{e}），保留可续接状态")
                    await notify_turn_stopped(session)
                else:
                    session.status = "error"
                    completion_exception = e
                    if getattr(e, "code", None) == "input_not_received":
                        logger.error("Sub session preparation rejected | session_id=%s | code=%s | message_id=%s",
                                     session.session_id, e.code, e.message_id)
                    else:
                        logger.error(f"Sub session {session.session_id} 首条消息执行异常: {e}", exc_info=True)
                    if session.runtime_kind != "native":
                        from src.core.provider_errors import present_session_error
                        failure_message = present_session_error(e).message
                    elif is_workflow_node:
                        failure_message = workflow_agent_failure_error(session_status=session.status, exception=e)
                    else:
                        failure_message = str(e)
                    notification = {
                        "type": "error", "from": session.session_id,
                        "content": f"子会话 {session.session_id} 运行出错: {failure_message}",
                        "status": "error",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
                    if session.parent_id:
                        notification["parent_session_id"] = session.parent_id
                    # 先发会话间失败消息，界面据此不再为同一次失败画第二条气泡。
                    if await notify_turn_failure(session, e):
                        notification["relayed_as_message"] = True
                    await self.notification_broadcaster.put(notification)
                    if session.parent_id:
                        from src.web.event_bus import event_bus

                        await event_bus.emit_chat({
                            "type": "notification", "session_id": session.parent_id, "data": notification,
                        })
            finally:
                # graph 完全结束后通知 agent.py，确保 record 已包含所有消息
                from src.workflow.checkpoint_results import notify_auto_completion
                notify_auto_completion(session, exception=completion_exception)

                session.updated_at = datetime.now(timezone.utc).isoformat()
                await session.async_save()
                self._sub_tasks.pop(session.session_id, None)
                self._signal_session_update(session.session_id)

        # 使用全新的空 context 创建 task，防止 LangChain callback manager
        # 通过 contextvars 穿透——否则子会话的 astream_events 事件会被主会话的
        # callback 捕获，导致子会话 token 串流到主会话的 WebSocket
        import contextvars
        from src.core.task_execution_budget import seed_execution_budget_context
        clean_ctx = contextvars.Context()  # 全新的空 context
        seed_execution_budget_context(clean_ctx)

        task = asyncio.create_task(
            _auto_first_message(), name=f"sub-{session.session_id}", context=clean_ctx
        )
        self._sub_tasks[session.session_id] = task

        from src.agent.session_creation_facts import session_creation_fields
        return {
            "success": True,
            "message": f"子会话 {session.session_id} 已创建并开始执行",
            **session_creation_fields(
                session,
                model_source=model_source,
                requested_reasoning_effort=requested_alias,
            ),
        }
