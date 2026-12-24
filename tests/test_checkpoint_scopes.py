"""The master gate and three invocation-kind gates remain independent."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

import src.config as config
from src.agent.session import AgentSession
from src.agent.session_checkpoint import CheckpointNotResumable, checkpoint_enabled, checkpoint_kind, checkpoint_preflight
from tests.test_checkpoint_cron_and_standalone import prepare_manager
from tests.test_session_checkpoint import build_session, install_saver, native_saver
from tests.test_tool_input_recovery import ScriptedModel

KINDS = ("standalone", "workflow", "cron")


@pytest.mark.parametrize("kind", KINDS)
def test_scope_settings_default_to_stage2_and_parse_independently(tmp_path, kind):
    original = config.load_session_checkpoint_settings({}, data_dir=tmp_path)
    assert original.enabled
    assert all(getattr(original, f"{item}_enabled") for item in KINDS)
    selected = config.load_session_checkpoint_settings({
        "SESSION_CHECKPOINT_ENABLED": "true",
        f"SESSION_CHECKPOINT_{kind.upper()}_ENABLED": "false",
    }, data_dir=tmp_path)
    assert selected.enabled
    assert not getattr(selected, f"{kind}_enabled")
    assert all(getattr(selected, f"{item}_enabled") for item in KINDS if item != kind)


def assign_kind(session, kind):
    if kind == "workflow":
        session.runtime_scope = "workflow"
        session.workflow_id, session.task_id, session.node_id = "wf", "task", "node"
    elif kind == "cron":
        session._checkpoint_kind = "cron"


# Each kind has its own fallback switch. Every row exercises all other kinds
# against the selected store.
@pytest.mark.parametrize("kind,backend", [
    ('standalone', 'sqlite'),
    ('cron', 'sqlite'),
    ('workflow', 'sqlite'),
])
def test_disabled_kind_runs_legacy_while_other_kinds_keep_native_storage(monkeypatch, tmp_path, kind, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            for selected in KINDS:
                monkeypatch.setattr(config, f"SESSION_CHECKPOINT_{selected.upper()}_ENABLED", selected != kind)
            session = build_session(monkeypatch, tmp_path)
            assign_kind(session, kind)
            session.setup_graph(ScriptedModel(responses=[AIMessage(content="legacy")]), [])
            assert checkpoint_kind(session) == kind
            assert not checkpoint_enabled(session)
            assert session._checkpoint_graph_builder is None
            assert await session.send_message("input", checkpoint_recipient={"kind": kind if kind in {"workflow", "cron"} else "session"}) == "legacy"
            assert session.session_checkpoint is None
            assert "session_checkpoint" not in session.to_dict()
            assert await saver.aget_tuple(session._checkpoint_config()) is None

            other = next(item for item in KINDS if item != kind)
            native = build_session(monkeypatch, tmp_path)
            assign_kind(native, other)
            native.setup_graph(ScriptedModel(responses=[AIMessage(content="native")]), [])
            assert checkpoint_enabled(native)
            assert await native.send_message("input", checkpoint_recipient={"kind": other if other in {"workflow", "cron"} else "session"}) == "native"
            assert native.session_checkpoint["kind"] == other
            from src.agent.checkpoint_turns import result_saved
            assert (await saver.aget_tuple(native._checkpoint_config()) is None) == result_saved(native)
            cold = AgentSession.from_dict(native.to_dict())
            assert checkpoint_kind(cold) == other
    asyncio.run(scenario())


@pytest.mark.parametrize("kind", KINDS)
def test_type_preflight_and_master_gate_do_not_require_disabled_storage(monkeypatch, kind):
    async def scenario():
        monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", True)
        for selected in KINDS:
            monkeypatch.setattr(config, f"SESSION_CHECKPOINT_{selected.upper()}_ENABLED", selected != kind)
        observed = []
        async def ready():
            observed.append("storage")
        monkeypatch.setattr("src.agent.checkpoint_storage.require_checkpoint_available", ready)
        await checkpoint_preflight(kind=kind)
        assert observed == []
        for selected in KINDS:
            if selected != kind:
                await checkpoint_preflight(kind=selected)
        assert len(observed) == 2
        monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
        for selected in KINDS:
            await checkpoint_preflight(kind=selected)
            assert not checkpoint_enabled(kind=selected)
        assert len(observed) == 2
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_cron_creation_uses_its_own_gate_before_session_preparation(monkeypatch, tmp_path, backend):
    import src.agent.session as session_module
    from src.cron.runner import run_job
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_STANDALONE_ENABLED", False)
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_CRON_ENABLED", True)
            monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
            monkeypatch.setattr(session_module, "_build_injection_content", lambda: ("", []))
            async def no_compression(self):
                return None
            monkeypatch.setattr(AgentSession, "_check_and_compress_messages", no_compression)
            manager = prepare_manager(monkeypatch, ScriptedModel(responses=[AIMessage(content="cron")]), [])
            from tests.test_checkpoint_cron_and_standalone import real_cron_fixture
            jobs, job = real_cron_fixture(monkeypatch, tmp_path, "fake-cron")
            try:
                await run_job(manager, jobs, job)
                assert job.last_status == "success" and job.completed == 1
                session = next(iter(manager.sessions.values()))
                assert session.session_checkpoint["kind"] == "cron"
                assert checkpoint_kind(AgentSession.load(session.session_id)) == "cron"
            finally:
                for session in manager.sessions.values():
                    await session.stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_disabled_cron_kind_survives_cold_load_without_checkpoint_reference(monkeypatch, tmp_path, backend):
    import src.agent.session as session_module
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_STANDALONE_ENABLED", True)
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_CRON_ENABLED", False)
            monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
            monkeypatch.setattr(session_module, "_build_injection_content", lambda: ("", []))
            async def no_compression(self):
                return None
            monkeypatch.setattr(AgentSession, "_check_and_compress_messages", no_compression)
            manager = prepare_manager(monkeypatch, ScriptedModel(responses=[AIMessage(content="first cron reply")]), [])
            result = await manager.create_sub_session(
                task_description="original cron input", agent_type="test", checkpoint_kind="cron",
            )
            original = manager.get_session(result["session_id"])
            task = manager._sub_tasks.get(original.session_id)
            if task is not None:
                await task
            try:
                await original.async_save(force=True, strict=True)
                serialized = original.to_dict()
                assert serialized["session_checkpoint_kind"] == "cron"
                assert "session_checkpoint" not in serialized
                storage_calls = []
                async def unavailable():
                    storage_calls.append("storage")
                    raise RuntimeError("disabled Cron must not inspect the store")
                monkeypatch.setattr("src.agent.checkpoint_storage.require_checkpoint_available", unavailable)
                restored = AgentSession.load(original.session_id)
                assert restored._checkpoint_kind == checkpoint_kind(restored) == "cron"
                assert not checkpoint_enabled(restored)
                await checkpoint_preflight(restored)
                restored.setup_graph(ScriptedModel(responses=[AIMessage(content="cold cron reply")]), [])
                assert await restored.send_message("cold follow-up") == "cold cron reply"
                with pytest.raises(CheckpointNotResumable):
                    await restored.resume_checkpoint()
                assert storage_calls == []
                assert "session_checkpoint" not in restored.to_dict()
                assert restored.to_dict()["session_checkpoint_kind"] == "cron"
                assert await saver.aget_tuple(restored._checkpoint_config()) is None
            finally:
                await original.stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize("raw", ["", "CRON", "unknown", {"kind": "cron"}, ["cron"], True])
def test_invalid_checkpoint_kind_metadata_is_ignored(raw):
    data = AgentSession(agent_type="test").to_dict()
    restored = AgentSession.from_dict({**data, "session_checkpoint_kind": raw})
    assert restored._checkpoint_kind is None
    assert checkpoint_kind(restored) == "standalone"
    assert "session_checkpoint_kind" not in restored.to_dict()
    assert "session_checkpoint" not in restored.to_dict()


@pytest.mark.parametrize("kind", KINDS)
def test_legal_checkpoint_kind_metadata_roundtrips_without_implying_a_checkpoint(kind):
    data = AgentSession(agent_type="test").to_dict()
    restored = AgentSession.from_dict({**data, "session_checkpoint_kind": kind})
    assert restored._checkpoint_kind == kind
    assert restored.to_dict()["session_checkpoint_kind"] == kind
    assert restored.session_checkpoint is None
    assert "session_checkpoint" not in restored.to_dict()
