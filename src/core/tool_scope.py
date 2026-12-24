"""Tool availability bound to trusted session metadata, never model arguments."""
from collections.abc import Mapping


SCOPE_KEY = "session_scope"
SCOPE_FIELDS = frozenset({"resource_owner", "agent_type", "lifecycle_profile"})


def tool_matches_session(tool, context: Mapping) -> bool:
    metadata = getattr(tool, "metadata", None) or {}
    if SCOPE_KEY not in metadata:
        return True
    scope = metadata[SCOPE_KEY]
    # A malformed declaration must not accidentally turn into unrestricted access.
    return bool(isinstance(scope, Mapping) and scope and set(scope) <= SCOPE_FIELDS
                and all(isinstance(value, str) and value and context.get(key) == value
                        for key, value in scope.items()))


def available_session_tools(tools, context: Mapping):
    return [tool for tool in tools if tool_matches_session(tool, context)]
