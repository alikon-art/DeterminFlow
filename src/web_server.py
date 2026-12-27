"""
FastAPI Web 服务入口 - 初始化共享实例，注册路由和 WebSocket，启动 uvicorn

重构后：不再在 app_state 上挂 compiled_main 和 lc_messages，
Graph 编译和消息累积已下沉到 AgentSession 内部。
"""
import asyncio
import logging
import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.agent.checkpoint_storage import (
    CheckpointUnavailableError,
    close_checkpointer,
    require_checkpoint_available,
)

from src.config import (
    AGENTS_CONFIG_FILE,
    BASE_DIR,
    BUILTIN_SKILLS_DIR,
    CONFIG_DIR,
    CRON_SCHEDULER_ENABLED,
    DATA_DIR,
    LOCAL_SKILLS_DIR,
    LOGS_DIR,
    MARKETPLACE_SKILLS_DIR,
    PLUGINS_DIR,
    PRESET_PHRASES_FILE,
    RESOURCE_OVERRIDES_DIR,
    RULES_CONFIG_FILE,
    RULES_DIR,
    SKILLS_CONFIG_FILE,
    TOOL_GROUPS_CONFIG_FILE,
    WORKFLOW_EXECUTOR_COUNT,
    WORKFLOW_EXECUTOR_MODE,
    WORKFLOW_EXECUTOR_RECOVERY_TIMEOUT_SECONDS,
    WORKFLOW_EXECUTOR_STARTUP_TIMEOUT_SECONDS,
    WORKFLOWS_DIR,
    ensure_dirs,
)
from src.extension_api import CoreRuntime
from src.extension_host import ExtensionManager, LayeredJsonConfig
from src.extension_host.gates import extension_route_guard
from src.extension_host.plugin_routes import router as plugin_router
from src.settings.about import about_version
from src.settings.routes import router as settings_router
from src.storage_retention.routes import router as storage_router
from src.token_calibration.routes import router as token_calibration_router
from src.extension_host.routes import router as extension_router
from src.mcp.client import MCPClient
from src.core.llm_client import create_startup_llm
from src.core.event_loop import log_running_event_loop
from src.core.parent_watch import start_parent_watch
from src.core.workspace_manager import WorkspaceManager
from src.core.approval_manager import ApprovalManager
from src.prompts.manager import PromptManager
from src.prompts import create_orchestrator
from src.skills.manager import SkillManager
from src.agent.session_manager import SessionManager
from src.tools import ToolRegistry, register_all_tool_factories
from src.web.api_routes import router as api_router
from src.web.connection_guard import ConnectionGuard
from src.roundtable.routes import router as roundtable_router
from src.web.workflow_routes import router as workflow_router, tasks_router
from src.web.workflow_node_control_routes import router as workflow_node_control_router
from src.web.attachment_routes import router as attachment_router
from src.web.mention_routes import router as mention_router
from src.web.project_routes import router as project_router
from src.web.static_files import WebAppFiles
from src.web.workspace_changes_routes import router as workspace_changes_router
from src.web.ws_handlers import handle_chat_ws, handle_events_ws
from src.account.routes import router as account_router
from src.skill_marketplace.routes import router as resource_marketplace_router

logger = logging.getLogger(__name__)


def _validate_prompt_template_references(agent_config_mgr, prompt_mgr):
    """校验所有 Agent 引用的 prompt_template 在 prompts_config.json 中均存在。缺失时仅记录警告，不阻止启动。"""
    available_templates = set(prompt_mgr.get_config().get("agents", {}).keys())
    agents = agent_config_mgr.get_all_agents()

    issues: list[str] = []
    for agent_type, agent_def in agents.items():
        pt = agent_def.get("prompt_template", "")
        if not pt:
            issues.append(f"  - Agent '{agent_type}' 缺少 prompt_template 字段")
        elif pt not in available_templates:
            issues.append(f"  - Agent '{agent_type}' 引用的模板 '{pt}' 不存在于 prompts_config.json")

    if issues:
        details = "\n".join(issues)
        logger.warning(
            f"prompt_template 校验发现以下问题（服务仍会启动）:\n{details}\n"
            f"可用的提示词模板: {', '.join(sorted(available_templates))}"
        )
    else:
        logger.info(f"prompt_template 交叉校验通过: {len(agents)} 个 Agent，{len(available_templates)} 个模板")


def create_cron_scheduler(session_mgr, job_mgr):
    """按配置创建调度器。关闭时返回 None，调用方仍保留 CronJobManager。"""
    if not CRON_SCHEDULER_ENABLED:
        logger.info("CronScheduler 已按配置关闭")
        return None
    from src.cron.scheduler import CronScheduler
    return CronScheduler(session_mgr, job_mgr)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI 生命周期管理，带错误隔离：初始化失败时清理已创建资源。"""

    setup_logging()
    ensure_dirs()
    runtime_role = os.getenv("DETERMINFLOW_RUNTIME_ROLE", "controller")
    log_running_event_loop(runtime_role)
    is_workflow_executor = runtime_role == "workflow-executor"
    if not is_workflow_executor:
        # Executors already watch the Controller themselves.
        start_parent_watch()
    split_controller = (
        not is_workflow_executor and WORKFLOW_EXECUTOR_MODE == "process"
    )
    extension_manager = app.state.extension_manager

    logger.info("正在初始化 Web 服务...")

    # 跟踪已创建的资源，用于失败时清理（按创建顺序）
    mcp = None
    agent_config_mgr = None
    session_mgr = None
    roundtable_mgr = None
    cron_scheduler = None
    storage_retention = None
    token_calibration = None
    workflow_mgr = None
    workflow_executor_pool = None
    inline_executor_leases = None
    account_service = None
    resource_marketplace_service = None

    async def _cleanup_on_failure():
        """初始化失败时按创建顺序的逆序清理已分配资源。"""
        if workflow_executor_pool:
            try:
                await workflow_executor_pool.stop()
            except Exception:
                logger.debug("Workflow Executor 清理失败", exc_info=True)
        if workflow_mgr:
            try:
                await workflow_mgr.shutdown_running_tasks()
                await workflow_mgr.shutdown_task_recovery()
            except Exception:
                logger.debug("workflow_mgr 恢复计时器清理失败", exc_info=True)
        if cron_scheduler:
            try:
                await cron_scheduler.stop()
            except Exception:
                logger.debug("cron_scheduler 清理失败", exc_info=True)
        if storage_retention:
            try:
                await storage_retention.stop()
            except Exception:
                logger.debug("storage_retention 清理失败", exc_info=True)
        try:
            from src.token_calibration.service import stop_token_calibration
            await stop_token_calibration(token_calibration)
        except Exception:
            logger.debug("token_calibration 清理失败", exc_info=True)
        if roundtable_mgr:
            try:
                await roundtable_mgr.shutdown()
            except Exception:
                logger.debug("roundtable_mgr 清理失败", exc_info=True)
        if session_mgr:
            try:
                await session_mgr.shutdown()
            except Exception:
                logger.debug("session_mgr 清理失败", exc_info=True)
        try:
            if is_workflow_executor:
                await extension_manager.stop_executor()
            else:
                await extension_manager.stop()
        except Exception:
            logger.debug("extension_manager 清理失败", exc_info=True)
        if agent_config_mgr:
            try:
                agent_config_mgr.stop_file_watcher()
            except Exception:
                logger.debug("agent_config_mgr 清理失败", exc_info=True)
        if mcp:
            try:
                await mcp.close()
            except Exception:
                logger.debug("mcp 清理失败", exc_info=True)
        if inline_executor_leases:
            inline_executor_leases.release()
        await close_checkpointer()

    try:
        try:
            await require_checkpoint_available()
        except CheckpointUnavailableError:
            # Keep HTTP reachable: each invocation still fails closed with 503.
            # Never silently recompile a checkpoint-enabled graph without a saver.
            logger.warning("checkpoint_unavailable: 检查点存储不可用，新运行将被拒绝")
        # Token 校准：所有进程记录样本、读取系数；只有 Controller 定期汇总。
        try:
            from src.token_calibration.service import start_token_calibration
            token_calibration = await start_token_calibration(controller=not is_workflow_executor)
        except Exception:
            logger.warning("Token 校准未启用，模型调用使用默认系数", exc_info=True)
        if not is_workflow_executor and WORKFLOW_EXECUTOR_MODE == "inline":
            from src.workflow.executor_pool import ExecutorLeaseGroup

            inline_executor_leases = ExecutorLeaseGroup.for_inline(
                DATA_DIR, WORKFLOW_EXECUTOR_COUNT,
            )
            await asyncio.to_thread(inline_executor_leases.acquire, 60.0)
        mcp = MCPClient()
        await mcp.connect_all()
        logger.info(f"MCP Server 已连接，加载了 {len(mcp.get_tools())} 个工具")

        # 初始化 SkillManager
        from src.skills.config_manager import SkillConfigManager
        skill_config_store = LayeredJsonConfig(
            SKILLS_CONFIG_FILE,
            extension_manager.resource_paths("skills"),
            dict_sections=("skills", "skill_configs"),
            list_sections=("groups",),
            override_file=RESOURCE_OVERRIDES_DIR / SKILLS_CONFIG_FILE.name,
            owner_enabled=extension_manager.is_running,
        )
        skill_config_mgr = SkillConfigManager(SKILLS_CONFIG_FILE, config_store=skill_config_store)
        skill_mgr = SkillManager(
            LOCAL_SKILLS_DIR,
            skill_config_mgr,
            builtin_skills_dir=BUILTIN_SKILLS_DIR,
            marketplace_skills_dir=MARKETPLACE_SKILLS_DIR,
            provenance_path=DATA_DIR / "resource-provenance.json",
            resource_roots=extension_manager.resource_paths("skill_bundles"),
            owner_enabled=extension_manager.is_running,
        )
        skill_mgr.initialize_if_empty()
        logger.info(f"SkillManager 已初始化，加载了 {skill_mgr.get_stats()['total']} 个 skills")

        if os.getenv("DETERMINFLOW_DESKTOP") == "1" and not is_workflow_executor:
            from src.account.portal import DEFAULT_ACCOUNT_URL, AccountPortalClient
            from src.account.service import CoreAccountService
            from src.skill_marketplace.portal import ResourceMarketplaceClient
            from src.skill_marketplace.service import SkillMarketplaceService

            app_version = os.getenv("DETERMINFLOW_APP_VERSION", "unknown")
            marketplace_url = os.getenv(
                "DETERMINFLOW_MARKETPLACE_URL",
                DEFAULT_ACCOUNT_URL,
            ).strip()
            account_url = os.getenv(
                "DETERMINFLOW_ACCOUNT_URL",
                marketplace_url,
            ).strip()
            allow_loopback_http = (
                os.getenv("DETERMINFLOW_ACCOUNT_ALLOW_HTTP") == "1"
                or os.getenv("DETERMINFLOW_MARKETPLACE_ALLOW_HTTP") == "1"
            )
            account_client = (
                AccountPortalClient(
                    account_url,
                    app_version=app_version,
                    allow_loopback_http=allow_loopback_http,
                )
                if account_url
                else None
            )
            account_service = CoreAccountService(
                data_dir=DATA_DIR,
                portal=account_client,
            )
            marketplace_client = (
                ResourceMarketplaceClient(
                    marketplace_url,
                    app_version=app_version,
                    allow_loopback_http=allow_loopback_http,
                )
                if marketplace_url
                else None
            )
            resource_marketplace_service = SkillMarketplaceService(
                data_dir=DATA_DIR,
                skill_manager=skill_mgr,
                marketplace=marketplace_client,
                account_session=account_service,
                embed_url=(
                    os.getenv("DETERMINFLOW_MARKETPLACE_EMBED_URL", "").strip()
                    or None
                ),
                allow_loopback_http=allow_loopback_http,
            )

        # 初始化 RuleManager
        from src.rules.config_manager import RuleConfigManager
        from src.rules.manager import RuleManager
        rule_config_store = LayeredJsonConfig(
            RULES_CONFIG_FILE,
            extension_manager.resource_paths("rules"),
            dict_sections=("rules", "rule_configs"),
            list_sections=("groups",),
            override_file=RESOURCE_OVERRIDES_DIR / RULES_CONFIG_FILE.name,
            owner_enabled=extension_manager.is_running,
        )
        rule_config_mgr = RuleConfigManager(RULES_CONFIG_FILE, config_store=rule_config_store)
        rule_mgr = RuleManager(
            RULES_DIR,
            rule_config_mgr,
            resource_roots=extension_manager.resource_paths("rule_bundles"),
            owner_enabled=extension_manager.is_running,
        )
        rule_mgr.initialize_if_empty()
        logger.info(f"RuleManager 已初始化，加载了 {rule_mgr.get_stats()['total']} 个 rules")

        # 初始化 AgentConfigManager
        from src.agent.config_manager import AgentConfigManager
        from src.agent.definition import set_agent_config_manager
        agent_config_store = LayeredJsonConfig(
            AGENTS_CONFIG_FILE,
            extension_manager.resource_paths("agents"),
            dict_sections=("agents",),
            owner_enabled=extension_manager.is_running,
        )
        agent_config_mgr = AgentConfigManager(AGENTS_CONFIG_FILE, config_store=agent_config_store)
        set_agent_config_manager(agent_config_mgr)
        logger.info(f"AgentConfigManager 已初始化，has_config={agent_config_mgr.has_config()}")

        # 启动 Agent 配置文件监听
        if not is_workflow_executor:
            agent_config_mgr.start_file_watcher(debounce_seconds=1.0)

        from src.config import PROMPTS_CONFIG_FILE
        prompt_config_store = LayeredJsonConfig(
            PROMPTS_CONFIG_FILE,
            extension_manager.resource_paths("prompts"),
            dict_sections=("agents",),
            owner_enabled=extension_manager.is_running,
        )
        prompt_mgr = PromptManager(config_store=prompt_config_store)
        if not is_workflow_executor:
            from src.prompts.global_instructions import migrate_global_instructions

            migrate_global_instructions(prompt_mgr)
        from src.session import PromptBuilder

        prompt_builder = PromptBuilder(
            prompt_manager=prompt_mgr,
            skill_manager=skill_mgr,
            rule_manager=rule_mgr,
        )
        preset_phrases_store = LayeredJsonConfig(
            PRESET_PHRASES_FILE,
            extension_manager.resource_paths("preset_phrases"),
            list_sections=("phrases",),
            owner_enabled=extension_manager.is_running,
        )
        preset_phrases_store.load()

        prompt_orchestrator = create_orchestrator(prompt_mgr, skill_mgr, rule_mgr)
        session_mgr = SessionManager()

        # 初始化 WorkspaceManager、ApprovalManager 和 UserInputManager
        workspace_mgr = WorkspaceManager()
        approval_mgr = ApprovalManager()
        user_input_mgr = session_mgr.user_input_manager
        session_mgr.inject_dependencies(
            workspace_manager=workspace_mgr,
            approval_manager=approval_mgr,
            user_input_manager=user_input_mgr,
            mcp_client=mcp,
            extension_manager=extension_manager,
            agent_config_manager=agent_config_mgr,
        )

        session_mgr.load_sessions(
            hot_runtime_scope=(
                "catalog"
                if is_workflow_executor
                else "interactive"
                if split_controller
                else None
            )
        )

        llm = create_startup_llm(streaming=True)

        # 初始化 WorkflowManager（必须在 ToolRegistry 之前，因为工厂闭包通过 session_mgr._workflow_manager 获取）
        from src.workflow.manager import WorkflowManager
        from src.workflow.runtime import WorkflowRuntimeFacade
        from src.workflow.script_library import configure_script_library
        extension_manager.provision_workflows(WORKFLOWS_DIR)
        configure_script_library(
            extension_manager.resource_paths("script_libraries"),
            owner_enabled=extension_manager.is_running,
            owner_environment=extension_manager.plugin_environment,
            owner_revision=extension_manager.resource_revision,
        )
        workflow_mgr = WorkflowManager(session_mgr, extension_manager=extension_manager)
        workflow_runtime = WorkflowRuntimeFacade(
            workflow_mgr,
            prompt_manager=prompt_mgr,
            prompt_builder=prompt_builder,
        )
        session_mgr.inject_dependencies(workflow_manager=workflow_mgr)
        logger.info("WorkflowManager 已初始化")

        # 初始化 ToolRegistry 并统一注册所有工具工厂
        registry = ToolRegistry(str(TOOL_GROUPS_CONFIG_FILE))
        register_all_tool_factories(registry,
            mcp_client=mcp, session_manager=session_mgr,
            prompt_manager=prompt_mgr,
            skill_manager=skill_mgr, rule_manager=rule_mgr,
            approval_manager=approval_mgr, llm_client=llm)
        runtime = CoreRuntime(
            app=app,
            session_manager=session_mgr,
            workflow_runtime=workflow_runtime,
            tool_registry=registry,
            event_publisher=None,
            services={
                "mcp_client": mcp,
                "agent_config_manager": agent_config_mgr,
                "prompt_manager": prompt_mgr,
                "prompt_builder": prompt_builder,
                "skill_manager": skill_mgr,
                "rule_manager": rule_mgr,
                "approval_manager": approval_mgr,
                "workspace_manager": workspace_mgr,
                "llm": llm,
                "_official_account_session": account_service,
            },
        )
        if is_workflow_executor:
            await extension_manager.start_executor(runtime)
        else:
            await extension_manager.start(runtime)
        agent_config_mgr.reload()
        skill_mgr.reload()
        rule_mgr.reload()
        prompt_mgr.reload()
        _validate_prompt_template_references(agent_config_mgr, prompt_mgr)
        logger.info(f"ToolRegistry 已初始化，注册了 {len(registry.get_tools())} 个工具元数据 + {len(registry.get_factory_names())} 个工厂")

        # 一次性创建全部功能工具实例（用于启动时的主会话 Graph）
        all_tools = registry.instantiate_all(
            session_manager=session_mgr, llm_client=llm,
            skill_manager=skill_mgr, rule_manager=rule_mgr,
            approval_manager=approval_mgr,
            workflow_manager=workflow_mgr)

        # 注入 PromptBuilder 和 ToolAssembler
        from src.session import ToolAssembler
        tool_assembler = ToolAssembler(
            session_manager=session_mgr,
            registry=registry,
            approval_manager=approval_mgr,
            skill_manager=skill_mgr,
            rule_manager=rule_mgr,
            llm_client=llm,
        )
        session_mgr.set_builders(prompt_builder, tool_assembler)
        logger.info("PromptBuilder 和 ToolAssembler 已注入到 SessionManager")

        if split_controller:
            from src.workflow.executor_pool import WorkflowExecutorPool
            from src.web.event_bus import event_bus

            async def _handle_executor_event(channel, event):
                if channel == "chat":
                    await event_bus.emit_chat(event)
                else:
                    await event_bus.emit_event(event)
                session_id = str(event.get("session_id") or "")
                if session_id and event.get("type") in {
                    "session_update", "stream_start", "chain_end", "error",
                }:
                    session_mgr.refresh_external_session(session_id)
                if event.get("type") == "wf_task_update":
                    workflow_id = str(event.get("workflow_id") or "")
                    task_id = str(event.get("task_id") or "")
                    if workflow_id and task_id:
                        workflow_mgr.signal_remote_task_update(
                            workflow_id, task_id,
                        )

            async def _recover_after_executor_restart(previous, current):
                reassigned = workflow_mgr.reassign_dead_executor_generation(
                    previous, current,
                )
                recovery = await workflow_executor_pool.client_for(
                    current.executor_id,
                ).call(
                    "recover_owned_tasks",
                    request_timeout_seconds=(
                        WORKFLOW_EXECUTOR_RECOVERY_TIMEOUT_SECONDS
                    ),
                )
                logger.warning(
                    "Workflow Executor 已完成死亡世代交接: old=%s new=%s "
                    "reassigned=%s recovery=%s",
                    previous.epoch,
                    current.epoch,
                    reassigned,
                    recovery,
                )

            workflow_executor_pool = WorkflowExecutorPool(
                WORKFLOW_EXECUTOR_COUNT,
                startup_timeout=WORKFLOW_EXECUTOR_STARTUP_TIMEOUT_SECONDS,
                on_restart=_recover_after_executor_restart,
                event_handler=_handle_executor_event,
            )
            await workflow_executor_pool.start()
            workflow_mgr.attach_execution_delegate(workflow_executor_pool)
            stale_reassigned = workflow_mgr.reconcile_executor_pool(
                workflow_executor_pool,
            )
            executor_recovery = {}
            for identity in workflow_executor_pool.identities:
                executor_recovery[identity.executor_id] = await (
                    workflow_executor_pool.client_for(identity.executor_id).call(
                        "recover_owned_tasks",
                        request_timeout_seconds=(
                            WORKFLOW_EXECUTOR_RECOVERY_TIMEOUT_SECONDS
                        ),
                    )
                )
            logger.info(
                "Workflow Executor Pool 已就绪: members=%s pids=%s "
                "reassigned=%s recovery=%s",
                [identity.executor_id for identity in workflow_executor_pool.identities],
                workflow_executor_pool.member_pids,
                stale_reassigned,
                executor_recovery,
            )

        if not is_workflow_executor:
            if split_controller:
                from src.workflow.executor_protocol import ExecutorIdentity

                recovery_summary = await workflow_mgr.recover_workflow_tasks(
                    executor_identity=ExecutorIdentity("controller", "inline"),
                )
            else:
                recovery_summary = await workflow_mgr.recover_workflow_tasks()
            logger.info("Workflow 任务恢复完成: %s", recovery_summary)

        # 仅恢复热目录中的交互主会话和仍在运行的 Workflow Main。
        # 已完成的 Workflow 历史保持冷数据，详情由 SessionManager 按需加载。
        recoverable_mains = [] if is_workflow_executor else [
            s for s in session_mgr.sessions.values()
            if s.session_type == "main" and s.status in ("running", "error", "completed")
            and (not split_controller or s.runtime_scope == "interactive")
        ]

        from src.core.model_manager import get_model_manager
        from src.agent.definition import get_agent_definition

        model_manager = get_model_manager()
        configured_models = set(model_manager.get_native_models())
        from src.session_runtime.activation import recover_delegate_main
        from src.session_runtime.availability import check_saved_native_model
        from src.session_runtime.errors import RuntimeUnavailableError

        for i, existing_main in enumerate(recoverable_mains):
            logger.info(f"恢复主会话 [{i+1}/{len(recoverable_mains)}]: {existing_main.session_id}")
            if existing_main.runtime_kind != "native":
                await recover_delegate_main(session_mgr, existing_main)
                continue
            try:
                check_saved_native_model(existing_main, model_manager=model_manager)
            except RuntimeUnavailableError as error:
                logger.info("主会话 %s 以只读方式恢复: %s", existing_main.session_id, error)
                continue
            agent_type = existing_main.agent_type or "main"
            agent_def = get_agent_definition(agent_type)
            is_workflow_runtime = existing_main.runtime_scope == "workflow"
            extension_context = await session_mgr._build_extension_prompt_context(
                agent_type,
                agent_def,
                session_type="workflow-main" if is_workflow_runtime else "main",
                workflow_id=existing_main.workflow_id or "",
            )
            session_tools = (
                tool_assembler.build(agent_type, session_type="main", is_workflow=True)
                if is_workflow_runtime
                else tool_assembler.filter_terminal_tools(
                    all_tools, session=existing_main, agent_definition=agent_def, startup_recovery=True,
                )
            )
            system_prompt = prompt_builder.build(
                agent_type,
                session=existing_main,
                session_type="main",
                tools=session_tools,
                is_workflow=is_workflow_runtime,
                extension_context=extension_context,
            )
            existing_main.refresh_system_prompt(system_prompt)
            existing_main.status = "running"
            # 保留会话自己的选择；已删除的旧模型回退到当前首个模型。
            session_model = existing_main.model_id
            if session_model not in configured_models:
                session_model = agent_def.model if agent_def else None
            if session_model not in configured_models:
                session_model = model_manager.get_default_model()
            if not existing_main.model_params and agent_def:
                existing_main.model_params = dict(agent_def.model_params or {})
            session_llm = create_startup_llm(
                model_override=session_model,
                streaming=True,
                model_params=existing_main.model_params,
            )
            existing_main.model_id = session_model
            existing_main.setup_graph(llm=session_llm, tools=session_tools)
            existing_main.start_consumer()
            session_mgr.register_runtime_session(existing_main)
            logger.info(f"主会话 {existing_main.session_id} 已恢复，Graph 已重新编译，消费循环已启动")

        cron_job_mgr = None
        if not is_workflow_executor:
            from src.roundtable.runner import RoundtableManager
            roundtable_mgr = RoundtableManager()
            roundtable_mgr.load_sessions()

            # 任务定义始终可读写。只有配置开启时才创建并启动按时间触发的调度器。
            from src.cron.jobs import CronJobManager
            cron_job_mgr = CronJobManager()
            cron_scheduler = create_cron_scheduler(session_mgr, cron_job_mgr)
            session_mgr.inject_dependencies(
                cron_scheduler=cron_scheduler,
                cron_job_manager=cron_job_mgr,
            )
            if cron_scheduler is not None:
                await cron_scheduler.start()
                logger.info("CronScheduler 已初始化并启动")

            # 存储自动管理（Controller 独占；开关默认全关）
            from src.storage_retention.service import StorageRetentionService
            from src.storage_retention.settings import StorageSettingsStore
            storage_retention = StorageRetentionService(
                settings_store=StorageSettingsStore(CONFIG_DIR / "storage_settings.json"),
                session_manager=session_mgr,
                data_dir=DATA_DIR,
            )
            await storage_retention.start()

        # 挂载到 app.state（移除了 compiled_main 和 lc_messages）
        app.state.mcp_client = mcp
        app.state.prompt_manager = prompt_mgr
        app.state.preset_phrases_store = preset_phrases_store
        app.state.extension_resource_stores = {
            "agents": agent_config_store, "prompts": prompt_config_store,
            "skills": skill_config_store, "rules": rule_config_store,
            "preset_phrases": preset_phrases_store,
        }
        app.state.prompt_orchestrator = prompt_orchestrator
        app.state.agent_config_manager = agent_config_mgr
        app.state.skill_manager = skill_mgr
        app.state.account_service = account_service
        app.state.resource_marketplace_service = resource_marketplace_service
        app.state.rule_manager = rule_mgr
        app.state.session_manager = session_mgr
        app.state.llm = llm
        app.state.all_tools = all_tools
        app.state.roundtable_manager = roundtable_mgr
        app.state.workspace_manager = workspace_mgr
        app.state.approval_manager = approval_mgr
        app.state.user_input_manager = user_input_mgr
        app.state.tool_registry = registry
        app.state.workflow_manager = workflow_mgr
        app.state.cron_scheduler = cron_scheduler
        app.state.storage_retention = storage_retention
        app.state.cron_job_manager = cron_job_mgr
        app.state.workflow_executor_pool = workflow_executor_pool

        # 将 skill_manager 和 rule_manager 注入到 session_manager（用于 create_main_session）
        session_mgr._skill_manager = skill_mgr
        session_mgr._rule_manager = rule_mgr

        logger.info("%s 初始化完成", "Workflow Executor" if is_workflow_executor else "Web 服务")

        # 启动全局 Session 定时刷盘管理器（内存缓存 + 5s 定时落盘）
        from src.agent.session import _persistence_manager
        _persistence_manager.start()
        logger.info("SessionPersistenceManager 已启动（5s 定时刷盘）")

    except Exception:
        logger.error("Web 服务初始化失败，正在清理已创建的资源...", exc_info=True)
        await _cleanup_on_failure()
        raise

    from src.terminal.manager import terminal_manager

    if not is_workflow_executor:
        terminal_manager.start()
    yield

    logger.info("正在关闭 Web 服务...")
    try:
        if workflow_executor_pool:
            await workflow_executor_pool.stop()
    except Exception:
        logger.warning("关闭 Workflow Executor 时忽略异常", exc_info=True)
    try:
        if workflow_mgr:
            await workflow_mgr.shutdown_running_tasks()
            await workflow_mgr.shutdown_task_recovery()
    except Exception:
        logger.warning("关闭 Workflow 重试计时器时忽略异常", exc_info=True)
    shutdown_steps = [
        ("AgentConfigManager.stop_file_watcher", lambda: agent_config_mgr.stop_file_watcher()),
        ("SessionManager.shutdown", lambda: session_mgr.shutdown()),
        ("ExtensionManager.stop", extension_manager.stop_executor if is_workflow_executor else extension_manager.stop),
        ("MCPClient.close", lambda: mcp.close()),
        ("CheckpointStorage.close", close_checkpointer),
    ]
    if not is_workflow_executor:
        shutdown_steps.insert(2, ("TerminalManager.shutdown", terminal_manager.shutdown))
    if cron_scheduler is not None:
        shutdown_steps.insert(1, ("CronScheduler.stop", lambda: cron_scheduler.stop()))
    if storage_retention is not None:
        shutdown_steps.insert(1, ("StorageRetention.stop", lambda: storage_retention.stop()))
    from src.token_calibration.service import stop_token_calibration
    shutdown_steps.insert(1, ("TokenCalibration.stop", lambda: stop_token_calibration(token_calibration)))
    if roundtable_mgr is not None:
        shutdown_steps.insert(
            -1,
            ("RoundtableManager.shutdown", lambda: roundtable_mgr.shutdown()),
        )
    for name, coro_fn in shutdown_steps:
        try:
            result = coro_fn()
            if hasattr(result, "__await__"):
                await result
        except Exception:
            logger.warning(f"关闭 {name} 时忽略异常", exc_info=True)
    if inline_executor_leases:
        inline_executor_leases.release()
    logger.info("Web 服务已关闭")


def setup_logging():
    from datetime import datetime
    from logging.handlers import RotatingFileHandler
    ensure_dirs()
    log_file = LOGS_DIR / f"{datetime.now().strftime('%Y-%m-%d')}-web.log"

    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, log_level, logging.INFO)

    # 使用 RotatingFileHandler 防止日志文件无限增长（10MB × 5 份）
    file_handler = RotatingFileHandler(
        log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8",
    )

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=[
            file_handler,
            logging.StreamHandler(),
        ],
    )

    # 抑制 httpx / urllib3 / asyncio / watchdog / openai 的 DEBUG 噪音
    for noisy in ("httpx", "httpcore", "urllib3", "asyncio", "watchfiles",
                   "watchdog", "openai", "openai._base_client"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ============ FastAPI 应用 ============

# CORS 配置：从环境变量 CORS_ORIGINS 读取（逗号分隔），默认允许本地开发地址。
# WebSocket 和本机模式下 HTTP 的来源检查、桌面接口的本机检查用同一份名单，
# 见 src/web/connection_guard.py 与 src/web/desktop_access.py。
_cors_origins_str = os.environ.get("CORS_ORIGINS", "")
if _cors_origins_str:
    _cors_origins = [o.strip() for o in _cors_origins_str.split(",") if o.strip()]
else:
    # 默认允许 localhost 和 127.0.0.1 常见端口，以及局域网访问
    _cors_origins = [
        "http://localhost:3000", "http://localhost:8020",
        "http://127.0.0.1:3000", "http://127.0.0.1:8020",
        "http://localhost:5173",  # Vite 默认端口
    ]
    # 如果 CORS_ORIGINS=* 则允许所有来源（仅用于开发环境）
    # 注意：allow_origins=["*"] 与 allow_credentials=True 组合违反 CORS 规范，
    # 浏览器会拒绝携带凭证的跨域请求。因此使用通配符时禁用 credentials。
_use_wildcard = _cors_origins_str == "*" or os.environ.get("CORS_ALLOW_ALL", "").lower() in ("true", "1", "yes")
if _use_wildcard:
    _cors_origins = ["*"]
    _cors_credentials = False  # CORS 规范不允许 * 与 credentials 同时使用
else:
    _cors_credentials = True

def create_app(extension_manager: ExtensionManager | None = None) -> FastAPI:
    """Build an application with an explicit set of installed extensions."""
    manager = extension_manager or ExtensionManager(
        BASE_DIR,
        config_file=CONFIG_DIR / "extensions.json",
        data_dir=DATA_DIR,
        workflows_dir=WORKFLOWS_DIR,
        plugins_dir=PLUGINS_DIR,
        reuse_prepared_resources=(
            os.getenv("DETERMINFLOW_RUNTIME_ROLE") == "workflow-executor"
        ),
    )
    from src import config as core_config

    docs_urls = {} if core_config.DETERMINFLOW_API_DOCS else {
        "docs_url": None, "redoc_url": None, "openapi_url": None,
    }
    application = FastAPI(
        title="DeterminFlow",
        description="可恢复、可审计的 AI 工作流运行框架",
        version=about_version(),
        lifespan=lifespan,
        **docs_urls,
    )
    application.state.extension_manager = manager
    application.state.cors_origins = tuple(_cors_origins)

    @application.exception_handler(CheckpointUnavailableError)
    async def checkpoint_unavailable_handler(_request, _error):
        return JSONResponse(
            status_code=503,
            content={
                "code": "checkpoint_unavailable",
                "message": "检查点存储不可用，请恢复存储连接后重试。",
            },
        )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=_cors_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Added last so it runs before CORS.
    application.add_middleware(
        ConnectionGuard,
        allowed_origins=_cors_origins,
        bind_host=core_config.WEB_HOST,
        local_host_check=core_config.DETERMINFLOW_LOCAL_HOST_CHECK,
        extra_host_names=core_config.DETERMINFLOW_LOCAL_HOST_CHECK_NAMES,
    )

    from src.terminal.session import TerminalError
    from src.web.terminal_routes import router as terminal_router

    @application.exception_handler(TerminalError)
    async def terminal_error_handler(_request, error: TerminalError):
        return JSONResponse(status_code=error.status, content={"detail": str(error)})

    application.include_router(terminal_router)
    application.include_router(api_router)
    if core_config.CLI_AGENT_SESSIONS_ENABLED:
        from src.cli_agent.bridge_routes import router as cli_bridge_router
        application.include_router(cli_bridge_router)
    application.include_router(settings_router)
    application.include_router(storage_router)
    application.include_router(token_calibration_router)
    application.include_router(roundtable_router)
    application.include_router(workflow_router)
    application.include_router(tasks_router)
    application.include_router(workflow_node_control_router)
    application.include_router(attachment_router)
    application.include_router(mention_router)
    application.include_router(project_router)
    application.include_router(workspace_changes_router)
    application.include_router(account_router)
    application.include_router(resource_marketplace_router)
    application.include_router(extension_router)
    application.include_router(plugin_router)
    for owner, router in manager.routers:
        application.include_router(
            router,
            dependencies=[Depends(extension_route_guard(manager, owner))],
        )

    @application.websocket("/ws/chat")
    async def ws_chat(ws: WebSocket):
        await handle_chat_ws(ws, application.state)

    @application.websocket("/ws/events")
    async def ws_events(ws: WebSocket):
        await handle_events_ws(ws, application.state)

    web_dist = BASE_DIR / "web" / "dist"
    if web_dist.exists():
        application.mount("/", WebAppFiles(directory=str(web_dist), html=True), name="static")
    return application


app = create_app()
