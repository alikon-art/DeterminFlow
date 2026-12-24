"""从 session.py 移出的工具调用槽位匹配。调用方仍从 session 按原名导入。"""
import json
from decimal import Decimal, InvalidOperation
from typing import Any

def _resolve_pending_tool_run_id(
    *,
    actual_tool_call_id: str,
    node_run_id: str,
    tool_name: str,
    pending_by_call_id: dict[str, str],
    pending_by_node_run_id: dict[str, str],
    pending_calls: dict[str, dict],
) -> str:
    """Resolve parallel tool completion by stable IDs, never completion order."""
    unique_run_id = pending_by_call_id.pop(actual_tool_call_id, "")
    if not unique_run_id:
        unique_run_id = pending_by_node_run_id.pop(node_run_id, "")
    if not unique_run_id:
        unique_run_id = next(
            (
                run_id
                for run_id, pending_call in pending_calls.items()
                if pending_call.get("name") == tool_name
            ),
            node_run_id,
        )
    for mapping in (pending_by_call_id, pending_by_node_run_id):
        for key, value in list(mapping.items()):
            if value == unique_run_id:
                mapping.pop(key, None)
    return unique_run_id


def _canonical_tool_args(value: Any) -> str:
    """Normalize tool arguments so callbacks can be matched independent of order."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)


def _build_tool_call_slots(
    output: Any,
    streamed_calls: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build model-order tool slots from the complete response with stream fallback."""
    slots: list[dict[str, Any]] = []
    seen_indices: set[int] = set()
    for position, tool_call in enumerate(getattr(output, "tool_calls", None) or []):
        if isinstance(tool_call, dict):
            index = tool_call.get("index", position)
            call_id = tool_call.get("id")
            name = tool_call.get("name")
            args = tool_call.get("args", {})
        else:
            index = getattr(tool_call, "index", position)
            call_id = getattr(tool_call, "id", None)
            name = getattr(tool_call, "name", None)
            args = getattr(tool_call, "args", {})
        try:
            normalized_index = int(index)
        except (TypeError, ValueError):
            normalized_index = position
        streamed = streamed_calls.get(normalized_index, {})
        slots.append({
            "index": normalized_index,
            "id": str(call_id or streamed.get("id") or ""),
            "name": str(name or streamed.get("name") or ""),
            "args": args if args is not None else streamed.get("args", {}),
        })
        seen_indices.add(normalized_index)

    for index, streamed in streamed_calls.items():
        if index in seen_indices:
            continue
        slots.append({
            "index": index,
            "id": str(streamed.get("id") or ""),
            "name": str(streamed.get("name") or ""),
            "args": streamed.get("args", {}),
        })
    return slots


def _resolve_tool_start_slot(
    event: dict[str, Any],
    slots: list[dict[str, Any]],
    claimed_indices: set[int],
) -> dict[str, Any]:
    """Resolve a tool-start callback to its model slot without callback ordering."""
    data = event.get("data") if isinstance(event.get("data"), dict) else {}
    metadata = event.get("metadata") if isinstance(event.get("metadata"), dict) else {}
    tool_input = data.get("input", {})
    candidates = [
        slot for slot in slots
        if int(slot.get("index", -1)) not in claimed_indices
    ]

    explicit_call_id = next(
        (
            str(source.get(key))
            for source in (event, data, metadata)
            for key in ("tool_call_id", "call_id")
            if source.get(key)
        ),
        "",
    )
    if not explicit_call_id and isinstance(tool_input, dict) and tool_input.get("type") == "tool_call":
        explicit_call_id = str(tool_input.get("id") or "")
    if explicit_call_id:
        matched = next(
            (slot for slot in candidates if slot.get("id") == explicit_call_id),
            None,
        )
        if matched is not None:
            claimed_indices.add(int(matched["index"]))
            return matched

    explicit_index: int | None = None
    for source in (event, data, metadata):
        for key in ("tool_call_index", "index"):
            if source.get(key) is None:
                continue
            try:
                explicit_index = int(source[key])
            except (TypeError, ValueError):
                continue
            break
        if explicit_index is not None:
            break
    if explicit_index is not None:
        matched = next(
            (slot for slot in candidates if int(slot.get("index", -1)) == explicit_index),
            None,
        )
        if matched is not None:
            claimed_indices.add(int(matched["index"]))
            return matched

    tool_name = str(event.get("name") or "unknown")
    input_key = _canonical_tool_args(tool_input)
    exact_matches = [
        slot for slot in candidates
        if slot.get("name") == tool_name
        and _canonical_tool_args(slot.get("args", {})) == input_key
    ]
    named_matches = [slot for slot in candidates if slot.get("name") == tool_name]
    if exact_matches:
        matched = exact_matches[0]
    elif named_matches:
        matched = named_matches[0]
    elif candidates:
        matched = candidates[0]
    else:
        matched = {
            "index": len(claimed_indices),
            "id": "",
            "name": tool_name,
            "args": tool_input,
        }
    claimed_indices.add(int(matched["index"]))
    return matched

