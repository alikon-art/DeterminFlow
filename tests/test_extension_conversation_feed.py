"""Tests for the shared conversation feed module."""

from __future__ import annotations

import subprocess
import sys

from src.agent.session_follow_ups import STEER_EVENTS
from src.core.conversation_feed import REVISIONED_EVENT_TYPES
from src.web.event_bus import EventBus


def test_conversation_feed_module_does_not_import_web_or_agent():
    code = (
        "import sys, src.core.conversation_feed; "
        "bad = [m for m in sys.modules if m in ('src.web', 'src.agent') "
        "or m.startswith(('src.web.', 'src.agent.'))]; "
        "assert not bad, bad"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_revisioned_event_types_and_event_bus_shared_dicts():
    assert REVISIONED_EVENT_TYPES == STEER_EVENTS | {
        "input_receipt",
        "stream_start",
        "token",
        "reasoning_token",
        "tool_call_delta",
        "tool_start",
        "tool_end",
        "model_retry",
        "stream_end",
        "chain_end",
        "error",
        "llm_usage",
    }
    bus = EventBus()
    assert bus._session_revisions is bus._sequencer._session_revisions
    assert bus._active_streams is bus._sequencer._active_streams
    bus._session_revisions["s1"] = 5
    assert bus.get_session_revision("s1") == 5
    bus.clear_session("s1")
    assert bus.get_session_revision("s1") == 0
