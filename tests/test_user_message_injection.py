import asyncio
from typing import Any

import pytest
from langchain_core.messages import HumanMessage

from src import config
from src.agent import session


def test_injection_builder_returns_enabled_sections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "USER_MESSAGE_INJECTION_ENABLED", True)
    monkeypatch.setattr(
        session,
        "_load_user_injection_config",
        lambda: {
            "sections": [
                {
                    "name": "request-time",
                    "content": "date={{date}}",
                    "enabled": True,
                    "order": 0,
                    "token_estimate": 3,
                }
            ]
        },
    )

    content, metadata = session._build_injection_content()

    assert content.startswith("date=")
    assert metadata == [
        {
            "name": "request-time",
            "content": content,
            "token_estimate": 3,
        }
    ]


def test_injection_builder_skips_all_sections_when_master_switch_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "USER_MESSAGE_INJECTION_ENABLED", False)

    def fail_if_loaded() -> dict[str, Any]:
        raise AssertionError("disabled injection must not load section configuration")

    monkeypatch.setattr(session, "_load_user_injection_config", fail_if_loaded)

    assert session._build_injection_content() == ("", [])


def test_record_restore_rebuilds_identical_model_input_and_ignores_product_context() -> None:
    injection_meta = [{"name": "request-time", "content": "date=2026-01-01", "token_estimate": 3}]
    original = session.AgentSession(session_type="sub", agent_type="test")
    original.record = [
        {
            "id": "msg_00001",
            "type": "user",
            "content": "查看当前作品",
            "injection_meta": injection_meta,
            "model_context": {"locale": "zh-CN"},
        }
    ]

    original._restore_lc_from_record()
    first_model_input = original.lc_messages[-1].content
    serialized = original._serialize_lc_messages(original.lc_messages)

    assert original.record[0]["content"] == "查看当前作品"
    assert serialized[-1]["content"] == "查看当前作品"
    assert serialized[-1]["injection_meta"] == injection_meta
    assert "model_context" not in serialized[-1]
    assert first_model_input == (
        "<SYSTEM_INJECTION>\ndate=2026-01-01\n</SYSTEM_INJECTION>\n"
        "<USER_MESSAGE>\n查看当前作品\n</USER_MESSAGE>"
    )

    restored = session.AgentSession(session_type="sub", agent_type="test")
    restored.context = {"messages": serialized}
    restored._restore_lc_from_context()
    assert restored.lc_messages[-1].content == first_model_input


def test_ordinary_user_snapshots_and_projection_keep_legacy_fields() -> None:
    ordinary = session.AgentSession(session_type="sub", agent_type="test")
    receipt = {"turn_id": "native-turn", "state": "received"}
    attachments = [{"name": "report.md", "absolute_path": "/tmp/report.md"}]
    message = HumanMessage(
        content="model prompt", name="user_name", id="native-message",
        additional_kwargs={"display_content": "display text", "record_message_id": "msg_00001",
                           "input_receipt": receipt, "attachments": attachments},
    )
    ordinary.lc_messages = [message]

    context = {"role": "user", "content": "display text", "name": "user_name", "input_receipt": receipt}
    assert ordinary._serialize_lc_messages(ordinary.lc_messages) == [context]
    assert ordinary.get_model_input_messages() == [{**context, "content": "model prompt"}]

    projected = ordinary._checkpoint_record_entry(message)
    assert projected == {
        "type": "user", "content": "display text", "name": "user_name",
        "input_receipt": receipt, "attachments": attachments,
    }
    assert ordinary._checkpoint_entry_key({**projected, "id": "msg_00001"}) == ("user", "display text", ())
    assert asyncio.run(ordinary._append_to_record(message)) == {
        "type": "user", "content": "model prompt", "name": "user_name", "id": "msg_00001",
    }

    ordinary.context = {"messages": [{**context, "id": "msg_00001", "attachments": attachments}]}
    ordinary.record = [{**projected, "id": "msg_00001"}]
    for restore in (ordinary._restore_lc_from_context, ordinary._restore_lc_from_record):
        restore()
        restored = ordinary.lc_messages[-1]
        assert restored.id is None
        assert restored.additional_kwargs == {"input_receipt": receipt}
