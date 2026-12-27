"""Exact Core implementations whose legacy result envelopes are reviewed.

This registry grants no replay, recovery, or business-effect authority. Same-name
plugin tools and replaced/wrapped implementations never inherit these rules.
"""
from importlib import import_module
from types import CodeType, FunctionType

_CORE_IMPLEMENTATIONS = {
    'read_file': ('src.tools.coding_tools', '_read_file', '_read_file'),
    'search_files': ('src.tools.coding_tools', '_search_files', '_search_files'),
    'search_file': ('src.tools.coding_tools', '_search_file', '_search_file'),
    'list_files': ('src.tools.coding_tools', '_list_files', '_list_files'),
    'list_code_definitions': ('src.tools.coding_tools', '_list_code_definitions', '_list_code_definitions'),
    'write_to_file': ('src.tools.coding_tools', '_write_to_file', '_write_to_file'),
    'replace_in_file': ('src.tools.coding_tools', '_replace_in_file', '_replace_in_file'),
    'apply_diff': ('src.tools.coding_tools', '_apply_diff', '_apply_diff'),
    'execute_command': ('src.tools.coding_tools', 'create_coding_tools_direct', '_exec_cmd_wrapper'),
    'ask_user': ('src.tools.coding_tools', '_ask_user', '_ask_user'),
    'get_system_prompt': ('src.tools.prompt_tools', 'create_prompt_tools', 'get_system_prompt'),
    'list_agent_types': ('src.tools.prompt_tools', 'create_prompt_tools', 'list_agent_types'),
    'update_system_prompt': ('src.tools.prompt_tools', 'create_prompt_tools', 'update_system_prompt'),
    'get_agent_definition': ('src.tools.resource_reference_tools', 'create_resource_reference_tools', 'read_agent'),
    'get_session_messages': ('src.tools.resource_reference_tools', 'create_resource_reference_tools', 'read_messages_async'),
    'get_skills': ('src.skills.tools', 'create_get_skills_tool', 'get_skills'),
    'get_rules': ('src.rules.tools', 'create_get_rules_tool', 'get_rules'),
    'list_workflows': ('src.workflow.tools', 'create_list_workflows_tool', '_list_workflows'),
    'get_workflow': ('src.workflow.tools', 'create_get_workflow_tool', '_get_workflow'),
    'list_tasks': ('src.workflow.tools', 'create_list_tasks_tool', '_list_tasks'),
    'get_task_status': ('src.workflow.tools', 'create_get_task_status_tool', '_get_task_status'),
    'get_task_result': ('src.workflow.main_result_tools', 'create_get_task_result_tool', '_get_task_result'),
    'read_task_artifact': ('src.workflow.main_result_tools', 'create_read_task_artifact_tool', '_read_task_artifact'),
    'get_node_messages': ('src.workflow.main_result_tools', 'create_get_node_messages_tool', '_get_node_messages'),
    'list_sessions': ('src.mcp.tool_adapter', 'create_session_tools', '_list_sessions'),
    'get_session': ('src.mcp.tool_adapter', 'create_session_tools', '_get_session'),
    'create_sub_session': ('src.mcp.tool_adapter', 'create_session_tools', '_create_sub_session'),
    'start_session': ('src.mcp.tool_adapter', 'create_session_tools', '_start_session'),
    'list_delegation_options': ('src.mcp.tool_adapter', 'create_session_tools', '_list_delegation_options'),
    'stop_session': ('src.mcp.tool_adapter', 'create_session_tools', '_stop_session'),
    'delete_session': ('src.mcp.tool_adapter', 'create_session_tools', '_delete_session'),
    'cronjob': ('src.tools.cron_tools', 'create_cronjob_tool', '_cronjob'),
}


def _contains_code(owner: CodeType, candidate: CodeType, name: str) -> bool:
    if owner is candidate and owner.co_name == name:
        return True
    return any(_contains_code(item, candidate, name)
               for item in owner.co_consts if isinstance(item, CodeType))


def is_core_tool_implementation(tool) -> bool:
    entry = _CORE_IMPLEMENTATIONS.get(getattr(tool, "name", None))
    implementation = getattr(tool, "coroutine", None) or getattr(tool, "func", None)
    if entry is None or not isinstance(implementation, FunctionType):
        return False
    module, owner_name, code_name = entry
    if implementation.__module__ != module:
        return False
    owner = getattr(import_module(module), owner_name)
    return _contains_code(owner.__code__, implementation.__code__, code_name)
