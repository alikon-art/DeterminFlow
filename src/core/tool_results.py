"""Native failure status: envelope `ok: false` for every tool; legacy shapes only for
exact reviewed Core implementations."""
import json

from langchain_core.messages import ToolMessage

from src.core.core_tool_implementations import is_core_tool_implementation


def normalize_core_tool_result(tool, result):
    if not isinstance(result, ToolMessage) or result.status == "error":
        return result
    try:
        value = json.loads(result.content) if isinstance(result.content, str) else result.content
    except (TypeError, ValueError):
        return result
    if isinstance(value, dict) and value.get("ok") is False:
        return result.model_copy(update={"status": "error"})
    if not is_core_tool_implementation(tool):
        return result

    def failed(item):
        return isinstance(item, dict) and (item.get("success") is False or item.get("ok") is False
            or bool(item.get("error")) or type(item.get("exit_code")) is int and item["exit_code"] != 0)

    # Batch deletion returns one explicit result per requested session. Preserve
    # successful siblings in the content, while exposing partial failure honestly.
    if failed(value) or (tool.name == "delete_session" and isinstance(value, list) and any(map(failed, value))):
        return result.model_copy(update={"status": "error"})
    return result
