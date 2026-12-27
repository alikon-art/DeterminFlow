"""从 session.py 移出的会话初始化、系统提示词和 Graph 挂接。"""
import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from langchain_core.messages import BaseMessage, SystemMessage

import src.config as config
from src.agent.session_checkpoint import checkpoint_enabled
from src.agent.session_message import SessionMessage


class SessionSetupMixin:
    def __init__(

        self,

        session_type: str = "main",

        parent_id: str | None = None,

        task_description: str = "",

        system_prompt: str = "",

        session_id: str | None = None,

        agent_type: str = "main",

        workspace_path: str | None = None,

        workflow_id: str | None = None,

        task_id: str | None = None,

        runtime_scope: str | None = None,

        model_params: dict[str, Any] | None = None,

        lifecycle_profile: str = "task",

        resource_owner: str = "",

        external_ref: str = "",

        scope_hash: str = "",

    ):

        self.session_id: str = session_id or uuid.uuid4().hex[:8]

        self.session_type: str = session_type

        self.parent_id: str | None = parent_id

        self.agent_type: str = agent_type

        self.workflow_id: str | None = workflow_id

        self.task_id: str | None = task_id

        self.lifecycle_profile: str = lifecycle_profile or "task"

        self.resource_owner: str = resource_owner

        self.external_ref: str = external_ref

        self.scope_hash: str = scope_hash

        if runtime_scope in {"interactive", "workflow"}:
            self.runtime_scope = runtime_scope
        elif session_type == "sub" and workflow_id:
            self.runtime_scope = "workflow"
        elif session_type == "main" and task_description.lstrip().startswith("Workflow:"):
            self.runtime_scope = "workflow"
        else:
            self.runtime_scope = "interactive"

        self.node_id: str = ""  # workflow 节点 ID（由 engine._execute_node 设置）

        self._on_node_complete: Callable | None = None  # workflow 节点完成回调（由 create_sub_session 设置）

        self._on_auto_complete: Callable | None = None  # auto_flow 自然结束回调
        self._auto_flow: bool = False                   # 是否启用自动流转

        self._on_record_append: Callable | None = None  # record 追加回调（由 create_sub_session 注册，用于 workflow 实时推送）

        self._on_reject_upstream: Callable | None = None  # reject_upstream 回调（由 create_sub_session 设置）

        self.status: str = "running"

        self.task_description: str = task_description

        self._system_prompt: str = system_prompt

        self.workspace_path: str | None = workspace_path

        self.created_at: str = datetime.now(timezone.utc).isoformat()

        self.updated_at: str = self.created_at



        # 会话记录（自有格式，完整历史，仅 append，用于持久化和前端 API）
        # 每条消息: {id, type, content, ...}
        self.record: list[dict] = []

        # 消息 ID 计数器（递增序号，从 1 开始）
        self._msg_counter: int = 0
        self.rolled_back_turns: list[dict] = []
        self.forked_from: dict[str, str] | None = None
        # 用户给对话起的标题；为空时依次用自动名称、task_description 和首条消息。
        self.custom_title: str | None = None
        # CLI 自己维护的名称，或按首条消息生成的名称（session_title）。
        self.auto_title: str | None = None
        # 发起来源与工作目录元数据（方案 3.8）
        self.origin_session_id: str | None = None
        self.origin_depth: int = 0
        self.project_id: str | None = None
        self.workspace_mode: str | None = None
        self.worktree: dict[str, str] | None = None
        # 第二期用户输入请求与等待回复状态（方案 3.10）
        self.pending_input: dict[str, Any] | None = None
        self.awaiting_reply: bool = False
        self.task_plan: list[dict[str, Any]] = []
        self.proposals: list[dict[str, Any]] = []
        self._turn_deferred_input_question: str | None = None
        self._turn_proposal_count: int = 0
        self._turn_wrap_up_recap: str | None = None

        # 当前会话使用的模型标识（如 "deepseek:deepseek-v4-pro"）
        # 子会话 model=null 时从此字段继承
        self.model_id: str | None = None
        # 当前 Graph 绑定的模型客户端，只在内存里，用来得知未明确选模型时实际调用谁。
        self._graph_llm: Any = None

        # 会话级模型参数；对话页切换推理强度后随会话持久化。
        self.model_params: dict[str, Any] = dict(model_params or {})
        # Workflow 节点的网关路由身份；压缩器请求沿用（仅内存，由会话管理器设置）。
        self.request_fingerprint: str | None = None
        # 关闭后不做任何压缩或截断，超过模型窗口时直接失败。
        self.disable_compression: bool = False

        # 包括直接构造的主会话：运行后不再跟随其他会话触发的配置刷新。
        # 仅保存内存快照，旧 JSON 格式不变；恢复后以恢复时的定义为起点。
        from src.agent.definition import get_agent_definition
        creation_agent = get_agent_definition(self.agent_type)
        self._creation_max_turns: int | None = (
            getattr(creation_agent, "max_turns", config.MAX_TOOL_ROUNDS)
        )

        # Token 使用监控数据（每次 API 调用覆盖最新值，供前端实时展示）
        self.token_usage: dict | None = None

        # Last terminal failure is persisted for authoritative snapshot recovery.
        self.last_error: dict[str, str] | None = None
        # 只放在内存里。需要跨重试保留的审查记录写在工作流节点状态中。
        self.moderation_recovery: dict | None = None

        # Interactive Main keeps the failed user turn separately from the stable
        # model context so the UI can offer an explicit, restart-safe retry.
        self.failed_turn: dict[str, Any] | None = None
        self.failed_turns: list[dict[str, Any]] = []
        self._retrying_failure_id: str | None = None
        self._retry_record_baseline: int | None = None
        self._failed_steer_follow_up_ids: dict[str, str] = {}
        # Native turns that end in a terminal failure while their user message
        # stays visible are marked by message id; the history is unchanged.
        self.turn_failures: list[dict[str, Any]] = []
        self._resumed_checkpoint_turn_id: str | None = None
        self._turn_failure_tool_started: bool = False
        # Set when the turn ends early without a terminal error (recursion
        # limit, content safety or content filter): it did not complete.
        self._turn_interrupted: bool = False
        # 本轮异常通知只发一次。这些标记不写入会话文件，进程重启后的通知不在这一波。
        self._turn_notice_sent: bool = False
        self._turn_reported_parent: bool = False
        self._turn_reported_origin: bool = False
        # 本轮用 send_message 回报过的会话，和送达本轮的会话间消息来源（agent_source）。
        self._turn_reported_targets: set[str] = set()
        self._turn_agent_sources: list[dict[str, Any]] = []
        self._turn_source: str = "human"
        self._turn_stopped_by_tool: bool = False
        # 整轮撤回后留下的代理输入，随会话持久化。格式见 session_held。
        self.held_messages: list[dict[str, Any]] = []
        # 每轮换一个新对象，stop_session 在等待前先取引用。
        self._turn_outcome: dict[str, bool] = {"rolled_back": False}
        self._turn_agent_input: dict[str, Any] | None = None
        self._first_task_input: dict[str, Any] | None = None
        self._interrupted_by_shutdown: bool = False

        # External resolvers may suspend a tool call without fabricating a
        # ToolMessage for the model. The original model tool_call_id remains
        # authoritative across persistence and process restarts.
        self.pending_tool_resolutions: dict[str, dict[str, Any]] = {}
        self.pending_tool_remaining_rounds: int | None = None
        self._invocation_checkpoint: dict[str, Any] | None = None
        self._invocation_recipient: dict[str, Any] = {"kind": "session"}

        # 累计 Token 使用数据（按 model_id 分组，用于工作流统计）
        # key = model_id (e.g. "deepseek:deepseek-v4-pro")
        # value = {"prompt_tokens": N, "completion_tokens": N, "total_tokens": N,
        #          "cached_tokens": N, "reasoning_tokens": N, "call_count": N}
        self._token_usage_cumulative: dict[str, dict[str, int]] = {}

        # 调用级 Token 账本。每条记录对应一次已完成的 LLM 响应；累计值继续
        # 单独保留，以兼容升级前的 Session 和现有实时 UI。
        self._token_usage_calls: list[dict[str, Any]] = []

        # LLM 调用次数计数器
        self._llm_call_count: int = 0

        # 本轮内存回调已经写入用量行、但消息和工具路由还没走完的 run_id。
        # 这组标记不进入 to_dict。进程重启后的事件重放仍按账本里的 run_id 去重。
        self._usage_rows_awaiting_output: set[str] = set()

        # LLM 上下文快照（OpenAI 标准格式，可压缩）
        # 持久化时和 record 一同保存，重启时直接加载避免重新压缩
        self.context: dict = {"messages": []}

        # LangChain 消息列表（BaseMessage 格式，用于 graph invoke）
        self.lc_messages: list[BaseMessage] = []

        # Content Exists Risk 诊断：保存触发审查时的完整消息快照
        self._safety_diagnostic_snapshot: list[BaseMessage] | None = None
        self._safety_diagnostic_request = None

        if self._system_prompt:
            self._sync_system_prompt_to_messages()



        # 预编译的 Graph 和工具列表

        self.compiled_graph: Any = None
        self.session_checkpoint: dict | None = None
        self._checkpoint_kind: str | None = None
        self._checkpoint_graph_builder: Any = None
        self._checkpoint_saver: Any = None
        self._checkpoint_resuming = False

        self.tools: list["BaseTool"] = []

        # 会话运行时：原生运行时保持现状；CLI 委托运行时把执行一轮
        # 交给 _delegate_runtime，DF record 只是投影，入模历史归 CLI。
        self.runtime_kind: str = "native"
        # Where this session's file and command tools run; for delegated-runtime sessions it does not mean the external CLI's own operations go through the execution environment.
        self.execution_target: str = "local"
        self.runtime_label: str | None = None
        self.runtime_has_history = False
        self.runtime_deactivated_reason: str | None = None
        self.runtime_terminated = False
        self.external_session_id: str | None = None
        self._delegate_runtime: Any = None
        self._delegate_host: SessionHost | None = None
        self.delegate_connected = False
        self.delegate_append_prompt: str | None = None
        self.delegate_bridge_tools: tuple["BaseTool", ...] = ()
        self.delegate_bridge_calls: list[str] = []
        self.delegate_bridge_send_targets: set[str] = set()

        # 并发保护锁：防止同一 session 被并发 invoke

        self._invoke_lock: asyncio.Lock = asyncio.Lock()



        # === 消息队列 + 消费循环 ===

        self.inbox: asyncio.PriorityQueue[SessionMessage] = asyncio.PriorityQueue()

        self._consumer_task: asyncio.Task | None = None
        self._native_inbox_closed = False
        # stop_session 每次清队列加一。已出队、还在等锁的消息据此作废。
        self._inbox_generation: int = 0
        self._inbox_waiting_message: SessionMessage | None = None
        self._inbox_ready_event: asyncio.Event = asyncio.Event()



        self._abort_requested: bool = False
        self._abort_event: asyncio.Event = asyncio.Event()
        # 只由 abort() 置位，用来打断正在等的模型调用。_abort_event 还会被
        # request_termination() 置位，封存撤销后这一轮要继续，不能共用。
        self._model_wait_abort_event: asyncio.Event = asyncio.Event()

        # 调用生命周期独立于 status；准备消息和压缩发生在 stream_start 之前，
        # 终止/删除也必须能识别并停止这一阶段。
        self._invocation_active: bool = False
        self._invocation_task: asyncio.Task | None = None
        self._invocation_done: asyncio.Event = asyncio.Event()
        self._invocation_done.set()
        self._termination_requested: bool = False
        self._active_turn_tool_started: bool = False
        self._handled_invocation_error: Exception | None = None

        # async_save 节流标志：避免高频保存占用线程池
        self._save_pending: bool = False
        self._save_dirty: bool = False
        self._save_lock: asyncio.Lock = asyncio.Lock()
        self._init_follow_ups()
        self._init_merge()
        self._invoke_waiters = 0
        self.storage_revision: int = 0

        # 当前 _invoke_graph 调用的事件回调（供 _emit_event 使用）
        self._current_event_callback: Callable[[dict], Awaitable[None]] | None = None
        # 由 SessionManager 绑定。任何注册会话即使调用方未显式传 callback，
        # 也必须走统一 chat 流协议。
        self._default_event_callback: Callable[[dict], Awaitable[None]] | None = None

        self._logger = logging.getLogger(f"session.{self.session_id}")



    # ============================================================

    # System Prompt Property（自动同步 lc_messages + context.messages）

    # ============================================================

    @property
    def system_prompt(self) -> str:
        """获取当前系统提示词文本。"""
        return self._system_prompt

    @system_prompt.setter
    def system_prompt(self, value: str):
        """设置系统提示词，自动同步到 lc_messages[0] 和 context.messages 首条。"""
        self._system_prompt = value
        if self.runtime_kind == "native":
            self._sync_system_prompt_to_messages()

    def _sync_system_prompt_to_messages(self) -> None:
        """将 self._system_prompt 同步为 lc_messages[0] 的 SystemMessage，
        并同步写入 context.messages 首条。"""
        if not self._system_prompt:
            return

        sys_msg = SystemMessage(content=self._system_prompt)

        # lc_messages：替换已有 SystemMessage 或插入位置 0
        if self.lc_messages and isinstance(self.lc_messages[0], SystemMessage):
            self.lc_messages[0] = sys_msg
        else:
            self.lc_messages.insert(0, sys_msg)

        # context.messages：替换已有 system role 或插入位置 0
        ctx_msgs = self.context.setdefault("messages", [])
        if ctx_msgs and ctx_msgs[0].get("role") == "system":
            ctx_msgs[0] = {"role": "system", "content": self._system_prompt}
        else:
            ctx_msgs.insert(0, {"role": "system", "content": self._system_prompt})

    # ============================================================

    # Graph 初始化

    # ============================================================



    def setup_graph(

        self,

        llm: "BaseChatModel",

        tools: list["BaseTool"],

    ) -> None:

        """

        初始化会话的 Graph 和工具。预编译 graph 并绑定到 session。

        在 session 创建后、第一次 send_message 前调用。



        Args:

            llm: LLM 客户端

            tools: 绑定的工具列表

        """

        if self.runtime_kind != "native":
            from src.session_runtime.errors import RuntimeUnavailableError
            raise RuntimeUnavailableError("委托会话不能编译原生图")

        from src.core.graph_builder import build_graph

        from src.agent.checkpoint_branch_access import constrain_branch_tools
        self.tools = tools = constrain_branch_tools(self, tools)

        graph = build_graph(llm=llm, tools=tools, checkpointed=checkpoint_enabled(self))
        self._checkpoint_graph_builder = graph if checkpoint_enabled(self) else None
        self._checkpoint_saver = None

        self.compiled_graph = graph.compile()
        self._graph_llm = llm

        # 注册到全局定时刷盘管理器
        import src.agent.session as session_module
        session_module._persistence_manager.register(self)

        self._logger.info(f"Graph 已编译: {len(tools)} 个工具")



    @property
    def effective_model_id(self) -> str | None:
        """当前 Graph 实际调用的模型。

        ``model_id`` 只表示明确选择，为空时跟随默认。这里不改写它，只在需要记录
        “用了哪个模型”时，从创建 Graph 时已解析好的客户端上取得结果。
        """
        if self.model_id and ":" in self.model_id:
            return self.model_id
        resolved = getattr(self._graph_llm, "resolved_model_id", None)
        if not resolved and not self.model_id:
            from src.core.llm_client import DeferredChatModel
            if isinstance(self._graph_llm, DeferredChatModel):
                # 建会话时还没有可用凭据，客户端到首次调用才按当时的默认模型创建。
                from src.core.model_manager import get_model_manager
                resolved = get_model_manager().get_default_model()
        return resolved if isinstance(resolved, str) and resolved else self.model_id

    def attach_delegate_runtime(
        self, runtime: Any, *, host: "SessionHost", tools: list["BaseTool"], kind: str | None = None
    ) -> None:
        """把 CLI 委托运行时挂到会话上，替代 setup_graph。

        compiled_graph 指向运行时对象，只用于满足"已初始化"检查；
        原生 Graph 路径不会在委托会话上执行。
        """
        self._delegate_runtime = runtime
        self._delegate_host = host
        self.runtime_kind = kind or str(getattr(runtime, "kind", "native"))
        self.delegate_bridge_tools = tuple(tools)
        self.tools = list(self.delegate_bridge_tools)
        self.compiled_graph = runtime
        self._checkpoint_graph_builder = None
        self._checkpoint_saver = None
        import src.agent.session as session_module
        session_module._persistence_manager.register(self)
        self._logger.info(f"已接入委托运行时: {self.runtime_kind}")

    @property
    def delegate_runtime(self) -> Any:
        return self._delegate_runtime

