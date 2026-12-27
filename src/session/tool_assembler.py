"""
ToolAssembler — 统一工具组装管理器

根据 agent_type 组装完整的工具列表：
- main: 通过 ToolRegistry 获取全部功能工具
- subagent: 通过 ToolRegistry 获取 available pool，经 create_sub_agent_tools() 过滤
- compressor: 无工具（空列表）
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.tools import StructuredTool

from src import config
from src.agent.definition import ALL_AGENT_DISALLOWED_TOOLS
from src.agent.session_scope import is_interactive_delegated_sub, is_interactive_main
from src.terminal import manager as terminal_service
from src.terminal.session import TerminalError
from src.tools.terminal_tools import TERMINAL_TOOL_NAMES, is_terminal_tool, terminal_caller_eligible

INTERACTIVE_MAIN_ONLY_TOOLS: frozenset[str] = frozenset({
    "update_plan",
    "wrap_up",
    "dismiss_proposal",
    "list_delegation_options",
})

SUB_SESSION_DISALLOWED_TOOLS: frozenset[str] = frozenset(
    ALL_AGENT_DISALLOWED_TOOLS | {"list_sessions", "get_session"} | INTERACTIVE_MAIN_ONLY_TOOLS
)

if TYPE_CHECKING:
    from src.agent.session import AgentSession
    from src.agent.session_manager import SessionManager
    from src.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


def _without_disallowed_session_views(tools, agent_type: str, agent_definition):
    """Drop view tools named by a main template's disallowed list, including legacy names."""
    from src.agent.definition import expand_legacy_session_view_names, get_agent_definition

    definition = agent_definition if agent_definition is not None else get_agent_definition(agent_type)
    raw = getattr(definition, "disallowed_tools", None) if definition is not None else None
    if not isinstance(raw, list):
        return tools
    blocked = set(expand_legacy_session_view_names(raw) or []) & {"list_sessions", "get_session"}
    if not blocked:
        return tools
    return [tool for tool in tools if tool.name not in blocked]


class ToolAssembler:
    """工具组装管理器。

    通过 ToolRegistry 获取工具工厂，消除直接 import 工厂函数的冗余。
    """

    def __init__(
        self,
        session_manager: "SessionManager",
        registry: "ToolRegistry",
        approval_manager: Any = None,
        skill_manager: Any = None,
        rule_manager: Any = None,
        llm_client: Any = None,
    ):
        self._session_mgr = session_manager
        self._registry = registry
        self._approval_mgr = approval_manager
        self._skill_mgr = skill_manager
        self._rule_mgr = rule_manager
        self._llm_client = llm_client

    def _resolve_prompt_template(self, agent_type: str) -> str:
        """解析 agent_type 对应的 prompt_template。"""
        from src.agent.definition import get_agent_definition
        agent_def = get_agent_definition(agent_type)
        if agent_def:
            return agent_def.prompt_template
        return "subagent"

    def build(
        self,
        agent_type: str,
        *,
        session_type: Literal["main", "sub"] = "main",
        interactive_sub: bool = False,
        **kwargs,
    ) -> list[StructuredTool]:
        """组装指定 agent_type 的完整工具列表。通过 AgentDefinition.prompt_template 路由，
        并按显式 session_type 施加能力门禁。

        Args:
            agent_type: Agent 类型（如 "main", "subagent" 等）
            session_type: 会话类型（"main" 或 "sub"）；"sub" 一律剔除所有编排工具
            interactive_sub: 是否为交互里派出的子代理；为真时剔除 ask_user，并固定带 send_message
            **kwargs:
                is_workflow_node: bool    # subagent — 是否注入 complete_node_task
                agent_definition: AgentDefinition  # subagent — agent 配置
                llm_client: LLM           # 可覆盖默认 LLM 客户端
                workspace_path: str       # 是否生成 coding tools（subagent 用）
                is_workflow: bool         # main — 是否注入 workflow 工具
                session: AgentSession    # 终端工具资格，使用实际会话属性

        Returns:
            LangChain StructuredTool 列表
        """
        if session_type not in ("main", "sub"):
            raise ValueError(f"不支持的会话类型: {session_type!r}")
        prompt_template = self._resolve_prompt_template(agent_type)

        if prompt_template == "main":
            tools = self._build_main(**kwargs)
            # Main 模板不走 resolve_agent_tools。旧查看工具名若写在 disallowed_tools
            # 里，这里只剔除映射后的 list_sessions 和 get_session。
            tools = _without_disallowed_session_views(
                tools, agent_type, kwargs.get("agent_definition"),
            )
        elif prompt_template == "compressor":
            tools = []
        else:
            # 未知模板（例如 Extension 提供的自定义 Agent 类型）
            # 统一按 subagent 路由工具，prompt sections 由 prompts_config 单独加载
            tools = self._build_subagent(**kwargs)

        if session_type == "sub":
            tools = [tool for tool in tools if tool.name not in SUB_SESSION_DISALLOWED_TOOLS]
        session = kwargs.get("session")
        is_workflow = bool(kwargs.get("is_workflow", False)) or (
            session is not None and getattr(session, "runtime_scope", None) == "workflow"
        )
        if session_type == "main" and (
            is_workflow or (session is not None and not is_interactive_main(session))
        ):
            tools = [tool for tool in tools if tool.name not in INTERACTIVE_MAIN_ONLY_TOOLS]
        if interactive_sub or (session is not None and is_interactive_delegated_sub(session)):
            tools = [tool for tool in tools if tool.name != "ask_user"]
            # 在白名单和黑名单之后加入，智能体定义去不掉它。工作流节点不走这里。
            if (
                prompt_template != "compressor"
                and not kwargs.get("is_workflow_node", False)
                and all(tool.name != "send_message" for tool in tools)
            ):
                from src.tools.communication_tools import create_send_message_tool
                tools.append(create_send_message_tool(self._session_mgr))
        return tools

    def filter_terminal_tools(
        self, tools: list[StructuredTool], *, session: AgentSession | None,
        agent_definition=None, is_workflow: bool = False,
        is_workflow_node: bool = False, startup_recovery: bool = False,
    ) -> list[StructuredTool]:
        """Apply terminal visibility to a final tool list, including startup recovery."""
        if not any(is_terminal_tool(tool) for tool in tools):
            return tools
        without_terminals = [tool for tool in tools if not is_terminal_tool(tool)]
        if (
            not config.terminal_enabled() or is_workflow or is_workflow_node
            or not terminal_caller_eligible(session)
        ):
            return without_terminals
        if agent_definition is None:
            from src.agent.definition import get_agent_definition

            agent_definition = get_agent_definition(session.agent_type)
        template = getattr(agent_definition, "prompt_template", "subagent")
        if template == "compressor":
            return without_terminals
        if template != "main":
            command_tools = [tool for tool in tools if tool.name == "execute_command"]
            if startup_recovery:
                # Recovery's legacy list contains every factory. Evaluate the
                # effective command permission without altering that list.
                from src.agent.definition import resolve_agent_tools

                command_tools = (
                    resolve_agent_tools(agent_definition, command_tools, []) if agent_definition else []
                )
            if not command_tools:
                return without_terminals
        if session.parent_id:
            try:
                terminal_service.terminal_manager.resolve_root(self._session_mgr, session.parent_id)
            except TerminalError:
                return without_terminals
        disallowed = set(getattr(agent_definition, "disallowed_tools", None) or ()) & TERMINAL_TOOL_NAMES
        return [tool for tool in tools if not is_terminal_tool(tool) or tool.name not in disallowed]

    def _build_main(self, **kwargs) -> list[StructuredTool]:
        """组装 main agent 工具：registry 中的全部功能工具。

        Main agent 始终可访问完整 Workflow Task 工具集。任务工具优先使用显式
        workflow_id/task_id，并依据 main_session_id 校验所有权；两者都省略时才从
        session context 读取最近任务作为兼容默认值。
        """
        llm_client = kwargs.get("llm_client", self._llm_client)

        deps: dict[str, Any] = dict(
            session_manager=self._session_mgr,
            llm_client=llm_client,
            skill_manager=self._skill_mgr,
            rule_manager=self._rule_mgr,
            approval_manager=self._approval_mgr,
            workflow_manager=getattr(self._session_mgr, "_workflow_manager", None),
        )

        all_tools = self.filter_terminal_tools(
            self._registry.instantiate_all(**deps), session=kwargs.get("session"),
            agent_definition=kwargs.get("agent_definition"), is_workflow=kwargs.get("is_workflow", False),
            is_workflow_node=kwargs.get("is_workflow_node", False),
        )

        logger.info(f"Main agent 工具组装完成: {len(all_tools)} 个")
        return all_tools

    def _build_subagent(self, **kwargs) -> list[StructuredTool]:
        """组装 sub agent 工具：registry 中的功能工具 + 通信工具。

        registry 提供 available pool（含 skills 工具），
        经 create_sub_agent_tools() 根据 agent_definition 过滤后，
        再由 resolve_agent_tools() 追加 send_message / complete_node_task。
        """
        from src.mcp.tool_adapter import create_sub_agent_tools

        is_workflow_node = kwargs.get("is_workflow_node", False)
        agent_definition = kwargs.get("agent_definition")
        workspace_path = kwargs.get("workspace_path", "")
        enable_complete_node_task = kwargs.get("enable_complete_node_task", True)
        enable_reject_upstream = kwargs.get("enable_reject_upstream", False)

        # 从 registry 获取全部功能工具作为 available pool
        available = self._registry.instantiate_all(
            session_manager=self._session_mgr,
            approval_manager=self._approval_mgr,
            skill_manager=self._skill_mgr,
            rule_manager=self._rule_mgr,
        )

        # 仅在 workspace_path 为空时剔除 coding 工具
        # （有 workspace → 保留全部，后续由 agent_definition.tools 白名单过滤）
        if not workspace_path:
            coding_names = {
                "read_file", "write_to_file", "replace_in_file",
                "search_files", "search_file", "list_files", "list_code_definitions",
                "apply_diff", "execute_command", "ask_user",
            }
            available = [t for t in available if t.name not in coding_names]

        candidate_terminals = [tool for tool in available if is_terminal_tool(tool)]
        sub_tools = create_sub_agent_tools(
            self._session_mgr,
            available_mcp_tools=[tool for tool in available if not is_terminal_tool(tool)],
            agent_definition=agent_definition,
            is_workflow_node=is_workflow_node,
            enable_complete_node_task=enable_complete_node_task,
            enable_reject_upstream=enable_reject_upstream,
        )

        sub_tools = self.filter_terminal_tools(
            [*sub_tools, *candidate_terminals], session=kwargs.get("session"),
            agent_definition=agent_definition, is_workflow=kwargs.get("is_workflow", False),
            is_workflow_node=is_workflow_node,
        )
        logger.info(f"Sub agent 工具组装完成: {len(sub_tools)} 个 (workflow={is_workflow_node})")
        return sub_tools
