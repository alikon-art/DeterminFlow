"""SessionManager 的 workflow 会话启动。"""
import logging
from pathlib import Path

logger = logging.getLogger("src.agent.session_manager")


class SessionManagerWorkflowMixin:
    async def start_session(
        self,
        *,
        caller_session_id: str,
        title: str,
        prompt: str,
        agent_type: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        workspace: str = "shared",
        branch_hint: str | None = None,
    ) -> dict:
        """Agent 发起新的独立侧栏会话（方案 3.2、3.6、3.7）。"""
        from src.agent.session_orchestration import start_originated_session

        return await start_originated_session(
            self,
            caller_session_id=caller_session_id,
            title=title,
            prompt=prompt,
            agent_type=agent_type,
            model=model,
            reasoning_effort=reasoning_effort,
            workspace=workspace,
            branch_hint=branch_hint,
        )

    async def init_workflow_main(
        self,
        llm_client,
        workflow_id: str,
        task_description: str = "",
        task_id: str | None = None,
    ) -> "AgentSession":
        """创建 workflow main session（供 engine.py 调用）。

        Chat main 和 workflow main 走同一流程，差异由 PromptBuilder 的
        is_workflow 参数和 ToolAssembler 的 agent_type="main" 自动处理。

        Returns:
            已初始化 Graph 并启动 consumer 的 AgentSession（未注册到 sessions dict）
        """
        from src.agent.session import AgentSession

        # 1. 创建 session
        session = AgentSession(
            session_type="main", agent_type="main",
            task_description=task_description or f"Workflow: {workflow_id}",
            workflow_id=workflow_id,
            task_id=task_id,
            runtime_scope="workflow",
        )

        # 2. 设置 workspace_path（共享 workflow workspace: data/workspaces/{workflow_id}/）
        if self._workspace_manager:
            ws_path = self._workspace_manager.create_workflow_workspace(workflow_id)
            session.workspace_path = str(ws_path)

        # 3. 收集扩展 Prompt 上下文
        self._refresh_agent_definitions_for_new_session()
        agent_type = session.agent_type
        from src.agent.definition import get_agent_definition
        agent_def = get_agent_definition(agent_type)
        self._remember_new_session_max_turns(session, agent_def)
        extension_context = await self._build_extension_prompt_context(
            agent_type,
            agent_def,
            session_type="workflow-main",
            workflow_id=workflow_id,
        )

        # 4. 构建提示词（is_workflow=True，workflow_only sections 自动生效）
        builder = getattr(self, '_prompt_builder', None)
        if builder:
            session.system_prompt = builder.build(
                agent_type,
                session=session,
                session_type="main",
                is_workflow=True,
                extension_context=extension_context,
            )

        # 5. 构建工具
        assembler = getattr(self, '_tool_assembler', None)
        wf_mgr = getattr(self, '_workflow_manager', None)
        tools = assembler.build(agent_type, session_type="main", is_workflow=True) if assembler else []

        # 6. 初始化 Graph
        session.setup_graph(llm=llm_client, tools=tools)
        session.start_consumer()
        session._default_event_callback = self._make_event_callback(session.session_id)

        logger.info(f"Workflow main 已创建: {session.session_id} (workflow={workflow_id})")
        return session

    async def init_workflow_main_for_pre_start(
        self,
        llm_client,
        workflow_id: str,
        task_id: str,
        definition: "WorkflowDef",
        parameter_values: dict[str, str],
    ) -> "AgentSession":
        """为预启动模式创建 workflow main session。

        与 init_workflow_main 的区别：
        - 注入完整的 workflow 上下文（通过 prompts_config.json workflow_only sections 管理）
        - 设置 task_id 到 session 上下文
        - 提前创建工作区目录
        """
        from src.agent.session import AgentSession

        # 1. 创建 session
        session = AgentSession(
            session_type="main", agent_type="main",
            task_description=f"Workflow: {workflow_id} (pre-start)",
            workflow_id=workflow_id,
            task_id=task_id,
        )

        # 2. 设置 workspace_path（共享 workflow workspace: data/workspaces/{workflow_id}/）
        if self._workspace_manager:
            ws_path = self._workspace_manager.create_workflow_workspace(workflow_id)
            session.workspace_path = str(ws_path)

        # 3. 收集扩展 Prompt 上下文
        self._refresh_agent_definitions_for_new_session()
        agent_type = session.agent_type
        from src.agent.definition import get_agent_definition
        agent_def = get_agent_definition(agent_type)
        self._remember_new_session_max_turns(session, agent_def)
        extension_context = await self._build_extension_prompt_context(
            agent_type,
            agent_def,
            session_type="workflow-main",
            workflow_id=workflow_id,
        )

        # 4. 构建系统提示词（is_workflow=True，workflow 上下文通过 prompts_config.json 管理）
        builder = getattr(self, '_prompt_builder', None)
        if builder:
            session.system_prompt = builder.build(
                agent_type,
                session=session,
                session_type="main",
                is_workflow=True,
                extension_context=extension_context,
                workflow_definition=definition,
            )
        else:
            from src.workflow.prompt_injector import (
                build_workflow_overview,
                build_workflow_structure,
                build_workflow_definition_json,
            )
            fallback = self._build_main_prompt_fallback(session)
            fallback += "\n\n" + build_workflow_overview(definition)
            fallback += "\n\n" + build_workflow_structure(definition)
            fallback += "\n\n" + build_workflow_definition_json(definition)
            session.system_prompt = fallback

        # 5. 构建工具（is_workflow=True 自动注入 workflow 工具）
        assembler = getattr(self, '_tool_assembler', None)
        tools = assembler.build(agent_type, session_type="main", is_workflow=True) if assembler else []

        # 6. 初始化 Graph
        session.setup_graph(llm=llm_client, tools=tools)
        session.start_consumer()
        session._default_event_callback = self._make_event_callback(session.session_id)

        logger.info(f"Workflow main (pre-start) 已创建: {session.session_id}")
        return session

    async def _notify_session_end(self, session: "AgentSession"):
        """Notify optional extensions after a session ends."""
        if self._extension_manager is not None:
            await self._extension_manager.notify_session_end(session)

    def _project_workspace_of(self, parent_id: str | None) -> str | None:
        """The parent's working directory when it is a project folder rather than a managed session folder."""
        parent = self.get_session(parent_id) if parent_id else None
        folder = getattr(parent, "workspace_path", None)
        if not folder or not self._workspace_manager:
            return None
        try:
            path = Path(folder).resolve()
            if path.is_relative_to(self._workspace_manager.base_dir.resolve()) or not path.is_dir():
                return None
        except OSError:
            return None
        return str(path)
