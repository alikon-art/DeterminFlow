"""Explicit offline pruning of unknown session rows whose source files are gone."""

from __future__ import annotations

import json
import os

import pytest

from src.session_index.journal import PendingJournal, maintenance_lock
from src.session_index.maintenance import SessionIndexMaintenance
from tests.test_session_index_store import database, save, store  # noqa: F401  (parametrized backend fixtures)


def unknown_rows(store):  # noqa: F811
    return {row["session_id"] for row in store.list_sessions(source_state="unknown", limit=1000)["items"]}


def test_prune_missing_deletes_only_absent_unknown_sources_and_restores_ready(store, capsys):  # noqa: F811
    from scripts.session_index import main

    _, missing_path = save(store, "missing")
    _, broken_path = save(store, "broken")
    save(store, "ready")
    assert store.replace_references("node", "wf/task", [{"session_id": "missing"}], source_revision=1)
    missing_path.unlink()
    broken_path.write_text("{broken")
    PendingJournal(store.data_dir).prepare("session", missing_path, 2)
    rebuilt = SessionIndexMaintenance(store).rebuild("session")
    assert rebuilt["scan_complete"] and not rebuilt["complete"]
    before = store.status()
    assert before["unknown_sessions"] == 2 and before["state"] == "repair_required"
    assert before["pending"]["source_kinds"] == ["session"]

    with pytest.raises(SystemExit) as refused:
        main(["prune-missing"], store=store)
    assert refused.value.code == 2
    assert main(["prune-missing", "--offline", "--dry-run"], store=store) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["dry_run"] is True and preview["examined"] == 2 and preview["missing"] == 1
    assert preview["deleted"] == 0 and preview["kept"] == {"source_present": 1}
    assert preview["scan_complete"] is True and preview["state"] == "repair_required"
    assert store.status() == before
    assert store.get_meta("scan:prune-missing:session") is None

    assert main(["prune-missing", "--offline"], store=store) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["deleted"] == 1 and result["missing"] == 1 and result["intents_discarded"] == 1
    assert result["kept"] == {"source_present": 1} and result["scan_complete"] is True
    assert result["state"] == "repair_required"
    after = store.status()
    assert after["unknown_sessions"] == 1 and after["source_errors"] == 1 and after["sessions"] == 2
    assert after["errors"][0]["source_id"] == "broken"
    assert after["progress"]["scan:prune-missing:session"]["deleted"] == 1
    assert after["pending"]["source_kinds"] == []
    assert not PendingJournal(store.data_dir).intent_path(missing_path).exists()
    assert store.get_session("broken")["source_state"] == "unknown"
    assert store.get_session("ready")["source_state"] == "ready"
    assert [row["session_id"] for row in store.get_references("missing")] == ["missing"]

    broken_path.unlink()
    pruned = SessionIndexMaintenance(store).prune_missing()
    assert pruned["deleted"] == 1 and pruned["kept"] == {} and pruned["state"] == "ready" and pruned["complete"] is True
    final = store.status()
    assert final["state"] == "ready" and final["complete"] and final["unknown_sessions"] == 0
    assert final["source_errors"] == 0 and final["sessions"] == 1 and final["references"] == 1
    repeated = SessionIndexMaintenance(store).prune_missing()
    assert repeated["examined"] == 0 and repeated["deleted"] == 0 and repeated["scan_complete"] is True


def test_prune_missing_is_bounded_resumes_past_kept_rows_and_keeps_unverifiable_sources(store, monkeypatch):  # noqa: F811
    _, dangling_path = save(store, "a-dangling")
    _, denied_path = save(store, "b-denied")
    _, gone_path = save(store, "c-gone")
    _, late_path = save(store, "d-gone")
    for path in (dangling_path, denied_path, gone_path, late_path):
        path.unlink()
    os.symlink(store.data_dir / "sessions/nowhere.json", dangling_path)
    SessionIndexMaintenance(store).rebuild("session")
    assert unknown_rows(store) == {"a-dangling", "b-denied", "c-gone", "d-gone"}
    original = SessionIndexMaintenance._stat_source

    def guarded(path):
        if path == denied_path:
            raise PermissionError(13, "synthetic denial", str(path))
        return original(path)

    monkeypatch.setattr(SessionIndexMaintenance, "_stat_source", staticmethod(guarded))
    maintenance = SessionIndexMaintenance(store)
    with pytest.raises(ValueError, match="limit"):
        maintenance.prune_missing(limit=0)
    with maintenance_lock(store.data_dir):
        with pytest.raises(RuntimeError, match="shared maintenance lock"):
            maintenance.prune_missing(limit=1)

    first = maintenance.prune_missing(limit=2)
    assert first["examined"] == 2 and first["deleted"] == 0 and first["scan_complete"] is False
    assert first["kept"] == {"source_present": 1, "PermissionError": 1} and first["cursor"] == "b-denied"
    second = maintenance.prune_missing(limit=1)
    assert second["examined"] == 1 and second["deleted"] == 1 and second["scan_complete"] is False
    assert second["cursor"] == "c-gone"
    third = SessionIndexMaintenance(store).prune_missing(limit=1)
    assert third["deleted"] == 1 and third["scan_complete"] is True and third["cursor"] == "d-gone"
    progress = store.get_meta("scan:prune-missing:session")
    assert progress["examined"] == 4 and progress["deleted"] == 2 and progress["scan_complete"] is True
    assert progress["kept"] == {"source_present": 1, "PermissionError": 1}
    assert unknown_rows(store) == {"a-dangling", "b-denied"}
    assert store.status()["state"] == "repair_required"

    restarted = maintenance.prune_missing(limit=1)
    assert restarted["examined"] == 1 and restarted["cursor"] == "a-dangling" and restarted["scan_complete"] is False
    assert store.get_meta("scan:prune-missing:session")["examined"] == 1
