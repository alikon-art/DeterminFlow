"""

REST API 路由 - 提供会话/记忆/提示词/系统状态的全部 REST 端点



所有接口通过 app.state 获取共享实例（MCPClient、SessionManager 等）

"""

import copy
import json
import os
import uuid
import logging
from datetime import datetime, timezone
from urllib.parse import urlparse

from typing import Any

import httpx


from fastapi import APIRouter, Request, HTTPException, Body, Depends
from src.web.checkpoint_branch_routes import router as checkpoint_branch_router, guard_generic_session_entry, read_generic_session
from src.web.session_meta_routes import router as session_meta_router
from src.agent.session_catalog import display_title
from src.core.model_manager import DEFAULT_MAX_CONTEXT_TOKENS
from src.core.tool_schema import provider_tool_schema
from src.resources.policy import ResourceReadOnlyError
from src.web.resource_routes import ResourcePolicyRoute, router as resource_router
from src.web.resource_metadata import with_resource_access, prompt_template_list, prompt_access, agent_config_with_access

from pydantic import BaseModel, ConfigDict, Field, SkipValidation, ValidationError



from src.agent import session_access, turn_activity
from src.agent.session_access import SESSION_ACTION_UNSUPPORTED, access_session
from src.web.event_bus import event_bus
from src.web.principals import web_principal
from src.core.utils import is_visible_to_frontend
from src.config import USER_INJECTION_CONFIG_FILE
from src.prompts.manager import BUILTIN_PROMPT_TEMPLATES, TemplateInUseError
from src.prompts.sections import (
    SectionOrderError,
    displayed_section_order,
    section_sort_order,
)



logger = logging.getLogger(__name__)



from .api_router import router
router.include_router(checkpoint_branch_router)
router.include_router(session_meta_router)
router.include_router(resource_router)


from .api_route_support import (
    _get_session_manager,
    _runtime_draining_response,
    _get_mcp_client,
    _get_prompt_manager,
    _get_prompt_manager_by_type,
    _get_runtime_registry,
    _get_agent_config_manager,
    _validate_requested_agent_type,
)

# 下面按原文件顺序导入。导入这些模块时会把路由注册到 router 上，不能调整先后。
from .api_session_routes import (
    SendMessageRequest,
    CreateMainSessionRequest,
    UpdateSessionModelRequest,
    list_sessions,
    get_session_tree,
    get_session_system_prompt,
    _session_effective_proposals,
    get_session_detail,
    resume_session_checkpoint,
    _session_checkpoint_control,
    stop_session_checkpoint,
    session_checkpoint_status,
    update_session_model,
    kill_session,
    abort_session,
    compress_session,
    send_without_session,
    send_to_session,
    submit_session_user_input,
    start_session_proposal_route,
    ignore_session_proposal_route,
    delete_session,
    list_session_runtimes,
    create_new_main_session,
)

from .api_prompt_tool_routes import (
    get_prompt,
    get_prompt_history,
    get_prompt_templates,
    delete_prompt_template,
    get_prompt_sections,
    get_system_status,
    list_tools,
    CreateToolGroupRequest,
    UpdateToolGroupRequest,
    create_tool_group,
    update_tool_group,
    delete_tool_group,
    list_agent_definitions,
    get_agent_types,
    UpdateAgentVisibilityRequest,
    update_agent_visibility,
)

from .api_graph_config_routes import (
    get_graph_structure,
    get_recent_events,
    OrchestrationPreviewRequest,
    orchestration_preview,
    UpdateConfigRequest,
    get_config,
    update_config_api,
    get_pending_approvals,
    ApprovalRejectRequest,
    approve_request,
    reject_request,
)

from .api_skill_routes import (
    _get_skill_manager,
    list_skills,
    get_skills_summary,
    get_skills_stats,
    CreateSkillGroupRequest,
    UpdateSkillGroupRequest,
    list_skill_groups,
    get_skills_in_group,
    create_skill_group,
    update_skill_group,
    delete_skill_group,
    SetSkillGroupsRequest,
    set_skill_groups,
    get_skill_detail,
    CreateSkillRequest,
    create_skill,
    UpdateSkillRequest,
    update_skill,
    delete_skill,
    toggle_skill,
    toggle_skill_workflow_only,
    set_skill_priority,
    reload_skills,
    get_workspace_tree,
    get_workspace_file,
    AssignSkillRequest,
    assign_skill,
    set_auto_inject,
)

from .api_rule_section_routes import (
    _get_rule_manager,
    get_rules_summary,
    get_rules_stats,
    CreateRuleGroupRequest,
    UpdateRuleGroupRequest,
    list_rule_groups,
    get_rules_in_group,
    create_rule_group,
    update_rule_group,
    delete_rule_group,
    SetRuleGroupsRequest,
    set_rule_groups,
    get_rule_detail,
    AssignRuleRequest,
    assign_rule,
    reload_rules,
    CreateRuleRequest,
    create_rule,
    UpdateRuleRequest,
    update_rule,
    delete_rule,
    toggle_rule_workflow_only,
    UpdateSectionRequest,
    UpdateSectionsRequest,
    AddSectionRequest,
    _get_prompt_manager_for_sections,
    get_sections_config,
    UpdateTemplateVariablesRequest,
    update_template_variables,
    update_section,
    update_sections,
    add_section,
    delete_section,
    reload_sections,
    rename_section,
)

from .api_agent_definition_routes import (
    UpdateAgentRequest,
    PromptSectionDraft,
    TemplateVariableDraft,
    AgentPromptDraft,
    AddAgentRequest,
    _validate_new_agent_name,
    _validate_prompt_binding,
    _compensate_agent_creation,
    get_agent_definitions_config,
    update_agent_definition,
    add_agent_definition,
    delete_agent_definition,
    reload_agent_definitions,
)

from .api_model_provider_routes import (
    UpdateModelProviderRequest,
    AddModelProviderRequest,
    DiscoverProviderModelsRequest,
    ProbeProviderModelRequest,
    CliProviderStatusRequest,
    ValidateModelConfigurationRequest,
    _PROVIDER_OWNER_HEADER,
    _active_provider_owner,
    _require_provider_write_access,
    get_model_providers,
    update_model_provider,
    add_model_provider,
    get_cli_provider_status,
    discover_provider_models,
    probe_provider_model,
    validate_provider_model,
    delete_model_provider,
    get_provider_schemas,
    prioritize_model_provider,
    get_all_models,
    get_default_model_params,
    set_default_model,
    get_compression_config,
    update_compression_config,
    get_compression_stats,
    get_compression_logs,
)

from .api_preset_cron_routes import (
    _load_preset_phrases,
    _save_preset_phrases,
    list_preset_phrases,
    create_preset_phrase,
    update_preset_phrase,
    delete_preset_phrase,
    _load_user_injection_config,
    _save_user_injection_config,
    get_user_injection_sections,
    update_user_injection_sections,
    add_user_injection_section,
    delete_user_injection_section,
    _get_cron_scheduler,
    _get_cron_job_manager,
    _get_cron_instances,
    CronScheduleRequest,
    CreateCronJobRequest,
    UpdateCronJobRequest,
    list_cron_jobs,
    create_cron_job,
    run_cron_job_now,
    update_cron_job,
    delete_cron_job,
    get_cron_status,
    get_cron_output,
)
