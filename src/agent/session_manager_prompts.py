"""SessionManager 的 Agent 定义、模型选择与提示词回退。"""
import logging

from src.agent.session import AgentSession
from src.extension_api import PromptContextRequest

logger = logging.getLogger("src.agent.session_manager")


class SessionManagerPromptMixin:
    def _refresh_agent_definitions_for_new_session(self) -> None:
        """新建会话前读取最新 Agent 定义。

        比较配置来源的 mtime 和大小，有变化才重新加载。
        已经创建的会话继续使用自己的 prompt、模型和 graph。
        """
        manager = getattr(self, "_agent_config_manager", None)
        if manager is None:
            from src.agent.definition import _agent_config_manager
            manager = _agent_config_manager
        refresh = getattr(manager, "reload_if_changed", None)
        if callable(refresh):
            refresh()

    def _remember_new_session_max_turns(self, session: AgentSession, agent_def) -> None:
        """把新会话自己的 max_turns 留在会话内存里。

        未知类型回退到 default 时不记录，之后仍按原来的查找处理。
        调用方显式传入的 max_rounds 不经过这里。
        """
        if agent_def is None or getattr(agent_def, "agent_type", None) != session.agent_type:
            return
        turns = getattr(agent_def, "max_turns", None)
        if isinstance(turns, int) and not isinstance(turns, bool):
            session.remember_creation_max_turns(turns)

    def get_effective_agent_definition(
        self,
        agent_type: str,
        *,
        model_override: str | None = None,
    ) -> dict | None:
        """Return the current execution identity through public dependencies."""
        builder = getattr(self, "_prompt_builder", None)
        prompt_manager = getattr(builder, "prompt_manager", None)
        if prompt_manager is None:
            raise RuntimeError(
                "SessionManager 缺少进程级 layered PromptManager；"
                "拒绝生成 Workflow Agent 运行身份"
            )
        from src.workflow.runtime import build_effective_agent_definition

        return build_effective_agent_definition(
            agent_type,
            prompt_manager=prompt_manager,
            prompt_builder=builder,
            model_override=model_override,
        )

    def verify_effective_agent_definition(
        self,
        agent_type: str,
        *,
        expected_sha256: str | None,
        model_override: str | None = None,
    ) -> str:
        """Check the frozen Agent identity and return the actual definition name.

        ``None`` skips the comparison for a Task whose frozen identity covers an
        option this edition no longer applies.
        """
        self._refresh_agent_definitions_for_new_session()
        from src.workflow.runtime import effective_agent_definition_sha256

        current = self.get_effective_agent_definition(
            agent_type,
            model_override=model_override,
        )
        if current is None:
            raise RuntimeError(f"Workflow Agent 定义不存在: {agent_type}")
        actual_sha256 = effective_agent_definition_sha256(current)
        if expected_sha256 is not None and actual_sha256 != expected_sha256:
            raise RuntimeError(
                "Workflow Agent 运行身份已漂移，拒绝启动新 session: "
                f"agent_type={agent_type}, expected={expected_sha256}, "
                f"actual={actual_sha256}"
            )
        return current["agent_type"]

    # ============================================================
    # Sub Session 创建（预编译 Graph + 自动发首条消息）
    # ============================================================

    async def _build_extension_prompt_context(
        self,
        agent_type: str,
        agent_def,
        *,
        session_type: str = "main",
        workflow_id: str = "",
    ) -> str:
        """Collect optional prompt fragments without knowing extension implementations."""
        if self._extension_manager is None:
            return ""
        return await self._extension_manager.build_prompt_context(PromptContextRequest(
            agent_type=agent_type,
            agent_definition=agent_def,
            session_type=session_type,
            workflow_id=workflow_id,
        ))

    def _resolve_sub_model(self, model_override: str | None, agent_def, parent_id: str | None) -> str | None:
        """子会话模型：显式覆盖 > Agent 定义 > 继承父会话。"""
        if model_override:
            return model_override
        if agent_def and agent_def.model:
            return agent_def.model
        if parent_id:
            parent_session = self.sessions.get(parent_id)
            if parent_session and parent_session.model_id:
                logger.info("Sub session 继承父会话 %s 的模型: %s", parent_id, parent_session.model_id)
                return parent_session.model_id
            logger.warning("Sub session 未配置模型且父会话 %s 无 model_id", parent_id)
        return None

    def _reject_cli_runtime(self, *, session_type: str, runtime_scope: str, model_id: str | None, runtime_kind: str,
                            is_workflow_node: bool = False, checkpoint_kind: str | None = None) -> dict | None:
        """CLI 委托运行时门禁与本机可用性；返回失败结果或 None。"""
        from src.cli_agent.capabilities import cli_runtime_ineligibility_reason
        from src.session_runtime.availability import registry_for_manager, resolve_cli_target
        from src.session_runtime.errors import RuntimeUnavailableError, session_runtime_failure

        reason = cli_runtime_ineligibility_reason(
            session_type=session_type, runtime_scope=runtime_scope,
            is_workflow_node=is_workflow_node, checkpoint_kind=checkpoint_kind,
        )
        if reason is not None:
            logger.warning("拒绝 CLI 委托运行时: model=%s reason=%s", model_id, reason)
            return {"success": False, "session_id": "", "error": "cli_runtime_not_eligible", "message": reason}
        try:
            resolve_cli_target(model_id, runtime_kind, registry_for_manager(self))
        except RuntimeUnavailableError as exc:
            return session_runtime_failure(exc, creating=True)
        return None

    def _build_main_prompt_fallback(self, session: "AgentSession") -> str:
        """Fallback：没有 PromptBuilder 时手动构建 main prompt。"""
        from src.prompts import create_orchestrator
        from src.prompts.manager import PromptManager
        prompt_mgr = PromptManager()
        skill_mgr = getattr(self, '_skill_manager', None)
        rule_mgr = getattr(self, '_rule_manager', None)
        orche = create_orchestrator(
            prompt_manager=prompt_mgr,
            skill_manager=skill_mgr,
            rule_manager=rule_mgr,
        )
        prompt = orche.build_effective_prompt(
            agent_type="main",
            skills_mode="auto_inject",
            include_rules=True,
        )
        from src.prompts.placeholders import build_session_meta_text, render_prompt_template
        return render_prompt_template(prompt, {"session_meta": build_session_meta_text(session)})

    def _build_sub_prompt_fallback(self, session, agent_def, agent_type, combined_append,
                                    is_workflow_node, upstream_summary):
        """Fallback：没有 PromptBuilder 时手动构建 sub prompt。"""
        from src.prompts import create_orchestrator
        from src.prompts.manager import PromptManager
        prompt_mgr = PromptManager()
        prompt_template = agent_def.prompt_template if agent_def else "subagent"

        if prompt_template == "compressor":
            from src.prompts.compressor_prompts import build_compressor_prompt
            config_sections = prompt_mgr.get_sections("compressor")
            return build_compressor_prompt(config_sections)

        skill_mgr = getattr(self, '_skill_manager', None)
        rule_mgr = getattr(self, '_rule_manager', None)
        orche = create_orchestrator(
            prompt_manager=prompt_mgr,
            skill_manager=skill_mgr,
            rule_manager=rule_mgr,
        )
        from src.session.prompt_builder import SUB_EXCLUDED_PROMPT_SECTIONS
        extra_tool_names = agent_def.tools if agent_def.tools and agent_def.tools != ["*"] else None
        prompt = orche.build_sub_agent_prompt(
            custom_append=combined_append,
            agent_type=agent_type,
            include_skills=(agent_def.include_skills if agent_def else True),
            skills_mode="discovery",
            include_rules=(agent_def.include_rules if agent_def else True),
            is_workflow_node=is_workflow_node,
            upstream_summary=upstream_summary,
            prompt_template=prompt_template,
            extra_tool_names=extra_tool_names,
            exclude_sections=SUB_EXCLUDED_PROMPT_SECTIONS,
        )
        from src.prompts.placeholders import build_session_meta_text, render_prompt_template
        return render_prompt_template(prompt, {"session_meta": build_session_meta_text(session)})
