"""社区版守护检查读的三份清单：钉死的接缝、删掉的模块、删掉的标识符。

合并上游时检查失败，不要靠改这个文件放行：先请维护者确认，确认之后才改。
"""

from __future__ import annotations

# --- 一、三处接缝 ---------------------------------------------------------

PRINCIPAL_KINDS = ("operator", "session_token", "plugin", "system")

# (文件, 函数, 身份种类)：允许构造 Principal 的地方，各一次。
PRINCIPAL_BUILDERS = (
    ("src/core/principal.py", "<module>", "operator"),
    ("src/core/principal.py", "session_token_principal", "session_token"),
)

# (文件, 函数)：允许提到 session_token_principal 的地方，各一次。<module> 是导入。
SESSION_TOKEN_REFERENCES = (
    ("src/cli_agent/bridge_routes.py", "<module>"),
    ("src/cli_agent/bridge_routes.py", "authorize_bridge_request"),
)

# (文件, 函数)：允许返回身份的函数。第三个只转交给第二个。
PRINCIPAL_FUNCTIONS = (
    ("src/core/principal.py", "session_token_principal"),
    ("src/web/principals.py", "web_principal"),
    ("src/web/api_route_support.py", "web_principal"),
)

PINNED_FILES = {
    "src/core/execution": (
        "__init__.py",
        "contracts.py",
        "local.py",
        "local_git.py",
        "local_process.py",
        "local_terminal.py",
        "local_upload.py",
        "resolver.py",
    ),
    "src/session_runtime": (
        "__init__.py",
        "activation.py",
        "availability.py",
        "catalog.py",
        "deactivation.py",
        "delegation_options.py",
        "errors.py",
        "features.py",
        "host.py",
        "inspection.py",
        "launch.py",
        "model_resolution.py",
        "registry.py",
    ),
}

# src/core/execution/resolver.py 里导入和定义的名字，以及除说明文字外的字符串。
RESOLVER_NAMES = (
    "Any",
    "Callable",
    "ExecutionEnvironment",
    "LocalExecutionEnvironment",
    "LocalExecutionSettings",
    "Mapping",
    "RunIO",
    "_build_local_environment",
    "annotations",
    "asyncio",
    "config",
    "execution_environment_for",
    "execution_environment_for_session",
    "execution_environment_for_target",
    "local_environment_factory",
)
RESOLVER_STRINGS = (
    "",
    "Unsupported execution target: ",
    "execution_target",
    "local",
    "workspace_path",
)

# src/core/execution/contracts.py 里各协议的公开成员。只钉名字，不钉参数和类型。
EXECUTION_PROTOCOL_MEMBERS = {
    "TerminalProcess": (
        "cleaned",
        "close",
        "foreground_group",
        "pid",
        "resize",
        "write",
    ),
    "ExecutionEnvironment": (
        "apply_diff",
        "create_worktree",
        "git_changes",
        "git_file_diff",
        "git_head_commit",
        "git_is_repository",
        "git_main_repository",
        "list_code_definitions",
        "list_files",
        "open_terminal",
        "read_file",
        "remove_worktree",
        "replace_in_file",
        "resolve_directory",
        "run_process",
        "run_shell",
        "save_upload",
        "search_file",
        "search_files",
        "write_to_file",
    ),
}

# src/extension_api/session_runtime.py 对外的名字和能力常量。
SESSION_RUNTIME_NAMES = (
    "CliProviderError",
    "CliQuotaExhausted",
    "CliRuntimeError",
    "DelegatedSessionRuntime",
    "SESSION_RUNTIME_CAPABILITIES",
    "SessionRuntimeDeclaration",
    "SessionRuntimeHost",
    "SessionRuntimeInstance",
    "SessionRuntimeStart",
    "SubscriptionQuota",
    "SubscriptionQuotaStatus",
    "SubscriptionQuotaWindow",
)
# 契约里各类的公开方法和字段。只钉名字，不钉参数和类型。
SESSION_RUNTIME_MEMBERS = {
    "CliRuntimeError": (
        "code",
    ),
    "CliProviderError": (
        "provider_error",
        "status_code",
    ),
    "CliQuotaExhausted": (
        "code",
        "resets_at",
    ),
    "SubscriptionQuota": (
        "rate_limit_type",
        "resets_at",
        "status",
    ),
    "SessionRuntimeStart": (
        "agent_type",
        "external_session_id",
        "max_turns",
        "model_name",
        "model_params",
        "parent_id",
        "provider",
        "session_id",
        "session_type",
        "task_description",
        "workspace_path",
    ),
    "SessionRuntimeHost": (
        "abort_requested",
        "append_projection",
        "bridge_launch",
        "emit",
        "record_usage",
        "remember_external_session_id",
        "remember_provider_turn_id",
        "report_connected",
        "report_title",
        "request_approval",
        "system_prompt",
        "write_private_file",
    ),
    "SessionRuntimeInstance": (
        "close",
        "run_turn",
    ),
    "DelegatedSessionRuntime": (
        "create",
        "inspect",
        "probe",
        "takeover",
    ),
    "SessionRuntimeDeclaration": (
        "bridge_tool_timeout_seconds",
        "capabilities",
        "cli",
        "executables",
        "execution",
        "kind",
        "label",
        "model_discovery",
        "usage_accounting",
    ),
}
SESSION_RUNTIME_CAPABILITY_CONSTANTS = {
    "APPROVAL_REQUESTS": "approval.requests",
    "HISTORY_DF_OWNED": "history.df_owned",
    "HISTORY_REWIND": "history.rewind",
    "METERING_PER_CALL": "metering.per_call",
    "PROMPT_APPEND": "prompt.append",
    "RECOVERY_STRICT": "recovery.strict",
    "SESSION_FORK": "session.fork",
    "SESSION_RESUME": "session.resume",
    "SUBAGENTS_DISABLE": "subagents.disable",
    "TERMINAL_TAKEOVER": "terminal.takeover",
    "TOOLS_IMAGES": "tools.images",
    "TOOLS_INJECT": "tools.inject",
    "TURN_INTERRUPT": "turn.interrupt",
    "TURN_STEER": "turn.steer",
}

# --- 二、删掉的模块（含它们的子模块）--------------------------------------

REMOVED_MODULES = {
    "src.memory": "记忆",
    "src.workflow.script_grants": "记忆",
    "src.workflow.task_meter": "记忆",
    "src.core.workspace_image": "持久工作区",
    "src.workspace": "持久工作区",
    "src.extension_host.process_adapter": "插件后台进程",
    "src.plugin_system.processes": "插件后台进程",
    "src.agent.detached_model_selection": "产品助手会话",
    "src.agent.extension_conversation": "产品助手会话",
    "src.agent.extension_sessions": "产品助手会话",
    "src.agent.system_reference_context": "产品助手会话",
    "src.core.inference_context": "推理上下文提供者",
    "src.core.model_response_billing": "模型调用计量",
    "src.mcp.remote_tools": "远端业务工具调用",
    "src.database.redact": "PostgreSQL",
    "src.web.worker": "专用工作进程入口",
    "src.development_config": "开发配置",
}

# 依赖里已经去掉的第三方包。启动时也不许加载。
REMOVED_PACKAGES = {
    "asyncpg": "PostgreSQL",
    "langgraph.checkpoint.postgres": "PostgreSQL",
    "psycopg": "PostgreSQL",
    "psycopg2": "PostgreSQL",
    "psycopg_pool": "PostgreSQL",
    "gunicorn": "专用工作进程入口",
    "hindsight_client": "记忆",
}

# --- 三、删掉的标识符（按完整名字匹配）------------------------------------

REMOVED_IDENTIFIERS = {
    "记忆": (
        "MemoryRuntimeService",
        "MemoryScopeAuthorizer",
        "MemorySettingsStore",
        "MemoryUnavailableError",
        "add_memory_capacity_guard",
        "add_memory_provider",
        "add_memory_scope_authorizer",
        "bind_memory_capacity_guards",
        "bind_task_meter",
        "long_term_memory",
        "memory_capacity_guards",
        "memory_providers",
        "memory_runtime",
        "memory_scope",
        "memory_scope_authorizers",
        "set_memory_runtime",
        "sync_memory_runtime",
    ),
    "持久工作区": (
        "WorkspaceRuntimeService",
        "WorkspaceSettingsStore",
        "add_workspace_provider",
        "add_workspace_scope_authorizer",
        "available_workspace_tools",
        "filter_workspace_tools",
        "hydrate_workspace_images_for_request",
        "prepare_workspace_context",
        "set_workspace_runtime",
        "sync_workspace_runtime",
        "workspace_providers",
        "workspace_runtime",
        "workspace_scope_authorizers",
        "workspace_settings_router",
    ),
    "插件后台进程": (
        "ExtensionProcess",
        "ProcessHealthCheck",
        "ProcessManager",
        "ProcessManagerError",
        "ProcessSpec",
        "ProcessStartError",
        "handle_managed_process_exit",
        "process_manager",
        "start_manifest_processes",
    ),
    "产品助手会话": (
        "ConversationFeedUnavailable",
        "DETACHED_CONVERSATION_PROFILE",
        "DETACHED_SESSION_MAX_CONCURRENT_INVOCATIONS",
        "EXTENSION_CONVERSATION_FEED",
        "ExtensionConversationMixin",
        "ExtensionSessionRuntime",
        "SESSION_CHECKPOINT_PLUGIN_ENABLED",
        "accepted_tool_resume",
        "build_accepted_tool_resume",
        "build_detached_session_tools",
        "checkpoint_branch_owner",
        "confirmed_model_selection",
        "detached_conversation",
        "model_selection_before_input",
        "model_selection_mode",
        "parse_accepted_tool_resume",
        "resume_tools",
        "settle_model_selection_input",
    ),
    "产品上下文": (
        "MAX_MODEL_CONTEXT_BYTES",
        "incoming_model_context",
        "model_context",
        "normalize_model_context",
        "prepare_turn_model_context",
    ),
    "调用上下文": (
        "_validate_invocation_context",
        "assert_branch_invocation",
        "invocation_context",
    ),
    "插件中间件": (
        "ExtensionMiddlewareGate",
        "add_middleware",
        "middleware_options",
    ),
    "任务级模型配置": (
        "TASK_OVERRIDE_ERROR_CODES",
        "apply_node_model_overrides",
        "apply_node_model_params_overrides",
        "model_params_override",
        "node_model_overrides",
        "node_model_params_overrides",
    ),
    "模型调用计量": (
        "BILLING_REQUEST_HEADER",
        "ModelCallAdmissionDenied",
        "ModelCallAdmissionUnavailable",
        "ModelCallAttribution",
        "active_model_call_meters",
        "add_model_call_meter",
        "billing_receipt",
        "bind_model_call_meters",
        "capture_response_billing",
        "model_admission_denied",
        "model_call_attribution",
        "model_call_denied",
        "model_call_meters",
        "model_response_billing",
        "request_billing_receipt",
        "seed_model_call_attribution_context",
    ),
    "推理上下文提供者": (
        "InferenceContextRequest",
        "add_inference_context_provider",
        "clear_inference_context_host",
        "inference_context_providers",
        "set_inference_context_host",
        "with_inference_context",
    ),
    "PostgreSQL": (
        "AsyncConnectionPool",
        "DF_DATABASE_POSTGRES_DSN",
        "DF_DATABASE_POSTGRES_DSN_FILE",
        "SESSION_CHECKPOINT_BACKEND",
        "SESSION_CHECKPOINT_POOL_MIN_SIZE",
        "SESSION_CHECKPOINT_POSTGRES_DSN",
        "SESSION_CHECKPOINT_POSTGRES_DSN_FILE",
        "SESSION_CHECKPOINT_POSTGRES_SCHEMA",
        "budgeted_async_connection",
        "install_dsn_redactor",
        "parse_postgres_schema",
    ),
    "远端业务工具调用": (
        "RemoteToolError",
        "RemoteToolResult",
        "call_remote_tool",
        "create_remote_tool_http_client",
        "list_remote_tools",
    ),
    "专用工作进程入口": ("StandardAsyncioWorker", "UvicornWorker"),
    "开发配置": ("prepare_development_config",),
}

# 只从入口去掉、内部还在用的名字：在这些路径下不许出现。
ENTRY_PATHS_BY_IDENTIFIER = {
    "execution_budget": ("src/web/", "src/extension_api/", "src/workflow/runtime.py"),
    "checkpoint_session_status": ("src/extension_api/", "src/workflow/runtime.py"),
    "resume_checkpoint_session": ("src/extension_api/", "src/workflow/runtime.py"),
    "stop_checkpoint_session": ("src/extension_api/", "src/workflow/runtime.py"),
    "wait_for_task_update": ("src/extension_api/", "src/workflow/runtime.py"),
}

_REFUSED = "拒绝表：插件或请求用到这个名字时报“社区版不提供”"
_DSN = "配了 PostgreSQL 就拒绝启动，要认得这个配置名"

# (文件, 标识符): 原因。对不上的例外也算失败。
IDENTIFIER_EXCEPTIONS = {
    **{
        ("src/extension_api/unsupported.py", name): _REFUSED
        for name in (
            "add_inference_context_provider",
            "add_memory_capacity_guard",
            "add_memory_provider",
            "add_memory_scope_authorizer",
            "add_middleware",
            "add_model_call_meter",
            "add_workspace_provider",
            "add_workspace_scope_authorizer",
            "checkpoint_session_status",
            "execution_budget",
            "node_model_overrides",
            "node_model_params_overrides",
            "resume_checkpoint_session",
            "stop_checkpoint_session",
            "wait_for_task_update",
        )
    },
    **{
        ("src/database/settings.py", name): _DSN
        for name in (
            "DF_DATABASE_POSTGRES_DSN",
            "DF_DATABASE_POSTGRES_DSN_FILE",
            "SESSION_CHECKPOINT_BACKEND",
            "SESSION_CHECKPOINT_POSTGRES_DSN",
            "SESSION_CHECKPOINT_POSTGRES_DSN_FILE",
        )
    },
    ("src/agent/checkpoint_branch_access.py", "detached_conversation"): "认出旧的产品助手会话并拒绝打开",
    ("src/core/tool_errors.py", "model_context"): "脱敏表里的字段名",
    ("src/web_server.py", "add_middleware"): "FastAPI 自己的方法，装跨域和主机名检查",
}
