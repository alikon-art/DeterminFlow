"""Extract only actual holders from the known Task and Cron JSON contracts."""
from __future__ import annotations


def _identity(data: dict, field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} is missing")
    return value


def task_owner_id(data: dict) -> str:
    return f"{_identity(data, 'workflow_id')}/{_identity(data, 'task_id')}"


def _turn_hint(data: dict, field: str) -> dict:
    """Preserve the source's actual turn binding without inferring a new one."""
    turn = data.get(field)
    if turn is None or turn == "":
        return {}
    if not isinstance(turn, str):
        raise ValueError(f"{field} must be a string or null")
    return {"turn_id": turn}


def task_reference_sets(data: dict) -> dict[str, list[dict]]:
    """The two sets share a Task owner, so removal includes empty sets.

    Node attempts are real Task history holders. Arbitrary input dictionaries,
    copied messages and checkpoint branch/origin metadata are not traversed.
    """
    task_owner_id(data)
    result: dict[str, list[dict]] = {"task": [], "node": []}
    main_id = data.get("main_session_id")
    if main_id is not None and not isinstance(main_id, str):
        raise ValueError("Task main_session_id must be a string or null")
    if isinstance(main_id, str) and main_id:
        result["task"].append({"session_id": main_id, "slot": "main_session_id"})

    def visit(state: dict, node_id: str, slot: str) -> None:
        session_id = state.get("session_id")
        if session_id is not None and not isinstance(session_id, str):
            raise ValueError("Node session_id must be a string or null")
        if isinstance(session_id, str) and session_id:
            result["node"].append({"session_id": session_id, "node_id": node_id, "slot": slot,
                                   **_turn_hint(state, "checkpoint_turn_id")})
        attempts = state.get("attempt_history", [])
        if not isinstance(attempts, list):
            raise ValueError("Node attempt_history must be an array")
        for index, attempt in enumerate(attempts):
            if not isinstance(attempt, dict):
                raise ValueError("Node attempt must be an object")
            attempt_id = attempt.get("session_id")
            if attempt_id is not None and not isinstance(attempt_id, str):
                raise ValueError("Node attempt session_id must be a string or null")
            if isinstance(attempt_id, str) and attempt_id:
                result["node"].append({"session_id": attempt_id, "node_id": node_id,
                                       "slot": f"{slot}.attempt_history[{index}]",
                                       **_turn_hint(attempt, "checkpoint_turn_id")})
        children = state.get("child_states", {})
        if not isinstance(children, dict):
            raise ValueError("Node child_states must be an object")
        for child_id, child in children.items():
            if not isinstance(child, dict):
                raise ValueError("Child node state must be an object")
            visit(child, str(child.get("node_id") or child_id), f"{slot}.child_states.{child_id}")

    states = data.get("node_states", {})
    if not isinstance(states, dict):
        raise ValueError("Task node_states must be an object")
    for node_id, state in states.items():
        if not isinstance(state, dict):
            raise ValueError("Node state must be an object")
        visit(state, str(state.get("node_id") or node_id), f"node_states.{node_id}")
    return result


def cron_references(data: dict) -> list[dict]:
    """jobs.json is one replaceable owner, including removed/empty Jobs."""
    jobs = data.get("jobs")
    if not isinstance(jobs, list):
        raise ValueError("Cron jobs must be an array")
    result = []
    for job in jobs:
        if not isinstance(job, dict):
            raise ValueError("Cron Job must be an object")
        job_id = _identity(job, "id")
        receipt = job.get("last_result_receipt")
        if receipt is None:
            continue
        if not isinstance(receipt, dict):
            raise ValueError("Cron result receipt must be an object")
        session_id = receipt.get("session_id")
        if session_id is not None and not isinstance(session_id, str):
            raise ValueError("Cron result session_id must be a string or null")
        if isinstance(session_id, str) and session_id:
            result.append({"session_id": session_id, "node_id": job_id,
                           "slot": "last_result_receipt", **_turn_hint(receipt, "turn_id")})
    return result
