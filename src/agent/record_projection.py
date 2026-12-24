"""Reconcile model messages with the display history from the event stream."""
from collections import Counter, defaultdict, deque

from src.agent.input_receipt import unaccepted_input
from src.core.turn_inputs import is_steer_entry


def record_entry_key(entry: dict) -> tuple:
    role = entry.get("type")
    if is_steer_entry(entry):
        return role, "steer", entry.get("id")
    if role == "tool":
        return role, entry.get("tool_call_id")
    calls = tuple(call.get("id") for call in entry.get("tool_calls", []))
    return role, entry.get("content", ""), calls


def model_record_entry(entry: dict) -> bool:
    return entry.get("type") in {"user", "assistant", "tool"} and not unaccepted_input(entry)


def record_matches_prefix(existing: list[dict], canonical: list[dict]) -> bool:
    if len(existing) > len(canonical):
        return False
    index = 0
    while index < len(existing):
        entry = canonical[index]
        if entry.get("type") == "tool":
            end = index + 1
            while end < len(existing) and canonical[end].get("type") == "tool":
                end += 1
            if Counter(map(record_entry_key, existing[index:end])) != Counter(map(record_entry_key, canonical[index:end])):
                return False
            index = end
        else:
            if record_entry_key(existing[index]) != record_entry_key(entry):
                return False
            index += 1
    return True


def merge_record_tail(existing: list[dict], canonical: list[dict], next_id) -> list[dict]:
    """Keep graph order, existing identities and the placement of display entries."""
    keyed = defaultdict(deque)
    # The live first input can still carry a preparing receipt. Match that
    # exact row while keeping unreceived historical inputs display-only.
    current_ids = {entry["id"] for entry in canonical if entry.get("id")}
    for index, entry in enumerate(existing):
        if model_record_entry(entry) or entry.get("id") in current_ids:
            keyed[record_entry_key(entry)].append(index)

    matches = {}
    merged = []
    for entry in canonical:
        candidates = keyed[record_entry_key(entry)]
        if candidates:
            index = candidates.popleft()
            matches[index] = len(merged)
            merged.append({**existing[index], **entry})
        else:
            merged.append({"id": entry.get("id") or next_id(), **entry})

    display = defaultdict(list)
    previous = -1
    for index, entry in enumerate(existing):
        if index in matches:
            previous = matches[index]
        elif not model_record_entry(entry):
            display[previous].append(entry)
    result = display[-1]
    for index, entry in enumerate(merged):
        result.append(entry)
        result.extend(display[index])
    return result
