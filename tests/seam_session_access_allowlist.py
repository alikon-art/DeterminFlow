"""Allowlists for entry-layer session access.

Keys are ``(relative path, qualified function, trigger symbol)``.
Values are allowed counts. Counts may only decrease, and a key belongs to
only one table.

``get_session`` is intentionally absent from ``SESSION_METHODS``. Rule 2
already counts every ``.get_session`` attribute, so a second entry would
describe the same access with a different symbol.
"""

from __future__ import annotations

SESSION_METHODS: dict[str, str] = {
    "activate_main_session": "entry_forbidden",
    "check_main_progress": "entry_forbidden",
    "check_sub_progress": "entry_forbidden",
    "checkpoint_session_status": "entry_forbidden",
    "delete_session": "entry_forbidden",
    "detach_saved_runtime_session": "entry_forbidden",
    "edit_message_to_session": "entry_forbidden",
    "fork_main_history": "entry_forbidden",
    "fork_session_checkpoint": "entry_forbidden",
    "fork_workflow_message": "entry_forbidden",
    "kill_session": "entry_forbidden",
    "list_session_checkpoint_branches": "entry_forbidden",
    "open_related_session": "entry_forbidden",
    "refresh_external_session": "entry_forbidden",
    "refresh_session_checkpoint_projection": "entry_forbidden",
    "related_sessions": "entry_forbidden",
    "resume_checkpoint_session": "entry_forbidden",
    "send_message_to_session": "entry_forbidden",
    "send_to_sub": "entry_forbidden",
    "session_checkpoint_history": "entry_forbidden",
    "session_runtime": "entry_forbidden",
    "stop_checkpoint_session": "entry_forbidden",
    "stop_session": "entry_forbidden",
    "switch_session_checkpoint_branch": "entry_forbidden",
    "update_session_meta": "entry_forbidden",
    "update_session_model": "entry_forbidden",
}

# Existing entry-layer reads and session-manager method references.
# Cleared once every entry-layer call routes through src/agent/session_access.py.
FROZEN: dict[tuple[str, str, str], int] = {}

# References whose receiver is not SessionManager.
RECOGNIZED: dict[tuple[str, str, str], int] = {
    # mgr is the roundtable manager from request.app.state.roundtable_manager, not SessionManager.
    ("src/roundtable/routes.py", "list_roundtables", ".sessions"): 1,
    # manager is the WorkflowManager returned by _ensure_http_mutation_allowed, not SessionManager.
    ("src/web/workflow_node_control_routes.py", "stop_workflow_checkpoint", "stop_checkpoint_session"): 1,
    ("src/web/workflow_node_control_routes.py", "workflow_checkpoint_status", "checkpoint_session_status"): 1,
}
