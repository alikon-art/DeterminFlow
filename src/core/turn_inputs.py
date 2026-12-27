"""User inputs can start a turn or be delivered within one."""
from collections.abc import Mapping
from copy import deepcopy

from langchain_core.messages import HumanMessage


def is_steer_entry(entry: Mapping) -> bool:
    return entry.get("input_kind") == "steer" and (entry.get("type") or entry.get("role")) == "user"


def is_turn_start_entry(entry: Mapping) -> bool:
    return (entry.get("type") or entry.get("role")) == "user" and not is_steer_entry(entry)


def is_steer_message(message) -> bool:
    return isinstance(message, HumanMessage) and message.additional_kwargs.get("df_input_kind") == "steer"


def is_turn_start_message(message) -> bool:
    return isinstance(message, HumanMessage) and not is_steer_message(message)


def steer_message_fields(message: HumanMessage) -> dict:
    """Persist the identity and attachments of an appended input."""
    kwargs = message.additional_kwargs
    fields = {"input_kind": "steer", "follow_up_id": kwargs.get("follow_up_id")}
    if message.id:
        fields["id"] = message.id
    if "attachments" in kwargs:
        fields["attachments"] = deepcopy(kwargs["attachments"])
    return fields


def restore_user_message(entry: Mapping, content: str | list) -> HumanMessage:
    from src.agent.message_context import compose_user_model_content

    steer = is_steer_entry(entry)
    injection_meta = entry.get("injection_meta")
    kwargs = {}
    if steer:
        kwargs.update(df_input_kind="steer", follow_up_id=entry.get("follow_up_id"))
        if "attachments" in entry:
            kwargs["attachments"] = deepcopy(entry["attachments"])
    elif entry.get("input_receipt"):
        kwargs["input_receipt"] = deepcopy(entry["input_receipt"])
    if entry.get("source"):
        kwargs["source"] = entry["source"]
    if isinstance(entry.get("agent_source"), dict):
        kwargs["agent_source"] = deepcopy(entry["agent_source"])
    if injection_meta:
        kwargs["injection_meta"] = deepcopy(injection_meta)
    if steer or injection_meta:
        kwargs["display_content"] = content
    message = HumanMessage(
        content=compose_user_model_content(content, injection_meta=injection_meta),
    )
    if steer and entry.get("id"):
        message.id = entry["id"]
    if entry.get("name"):
        message.name = entry["name"]
    if kwargs:
        message.additional_kwargs = kwargs
    return message
