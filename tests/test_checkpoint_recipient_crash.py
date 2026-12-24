"""SIGKILL cannot replay model/tools or double receive Cron results."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest


def child(path, backend, kind, mode):
    return subprocess.Popen([sys.executable, str(Path(__file__).with_name("checkpoint_recipient_process.py")),
                             backend, str(path), kind, mode], env=os.environ.copy(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)


# Kills the writer at real receipt boundaries, then cold-starts a receiver
# against committed state.
@pytest.mark.slow
@pytest.mark.parametrize("backend,kind,window", [
    ("sqlite", "workflow", "before-receiver"),
    ("sqlite", "cron", "before-receiver"),
    ("sqlite", "cron", "before-jobs"),
    ("sqlite", "cron", "after-jobs"),
])
def test_cold_recipient_redelivery_after_sigkill(tmp_path, backend, kind, window):
    path = tmp_path / "crash"
    process = child(path, backend, kind, window)
    try:
        deadline = time.monotonic() + 30
        while not (path / "ready").exists():
            if process.poll() is not None:
                output, error = process.communicate()
                pytest.fail(f"fixture exited: {output.decode()} {error.decode()}")
            assert time.monotonic() < deadline, "recipient window was not reached"
            time.sleep(.02)
        before_jobs = json.loads((path / "cron/jobs.json").read_text())["jobs"][0] if kind == "cron" else None
        before_counts = [(path / name).read_text() for name in ("model-calls", "tool-calls")]
        assert [len(value.splitlines()) for value in before_counts] == [2, 1]
        process.send_signal(signal.SIGKILL)
        process.communicate(timeout=5)
        assert process.returncode == -signal.SIGKILL
        resumed = child(path, backend, kind, "resume")
        output, error = resumed.communicate(timeout=30)
        assert resumed.returncode == 0, f"{output.decode()} {error.decode()}"
        assert [(path / name).read_text() for name in ("model-calls", "tool-calls")] == before_counts
        result = json.loads((path / "resumed.json").read_text())
        identity = json.loads((path / "identity.json").read_text())
        persisted = json.loads((path / f"{identity['session_id']}.json").read_text())
        assert persisted["session_checkpoint"]["result_saved_turn_id"] == identity["turn_id"]
        if kind == "cron":
            job = json.loads((path / "cron/jobs.json").read_text())["jobs"][0]
            assert job["completed"] == 1
            assert job["last_result_receipt"] == identity
            assert len(list((path / "cron/output/recipient-cron").glob("*.md"))) == 1
            from datetime import datetime
            delta = datetime.fromisoformat(job["next_run_at"]) - datetime.fromisoformat(job["last_run_at"])
            assert 600 <= delta.total_seconds() <= 660
            from src.cron.jobs import CronJobManager
            from src.cron.types import CronJob
            manager = CronJobManager()
            typed_job = CronJob.from_dict(job)
            completed_at = datetime.fromisoformat(job["last_run_at"])
            expected = manager._compute_next_run(typed_job, base=completed_at)
            expected = manager._apply_jitter(typed_job, expected, manager._get_period_seconds(typed_job))
            assert job["next_run_at"] == expected.isoformat()
            if window == "after-jobs":
                assert job["next_run_at"] == before_jobs["next_run_at"]
            assert job["last_run_at"] == persisted["session_checkpoint"]["cron_source"]["result_completed_at"]
            assert result["cron_result"]["message"] == "已接收"
            if window == "after-jobs":
                assert result["cron_result"]["status"] == "already_received"
        else:
            assert result["status"] == "completed"
            assert result["node_states"]["writer"]["summary"] == "durable recipient result"
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)


# A real crash and cold continuation verify that redelivery still uses the
# original persisted turn.
@pytest.mark.slow
@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("kind,window,resume_mode", [("workflow", "after-task", "resume-tail"),
                                                    ("cron", "before-receiver", "resume-manual")])
def test_sigkill_old_result_stays_exact_after_a_new_turn_and_redelivery_never_replays(tmp_path, backend, kind, window, resume_mode):
    path = tmp_path / "old-turn-crash"
    process = child(path, backend, kind, window)
    try:
        deadline = time.monotonic() + 30
        while not (path / "ready").exists():
            if process.poll() is not None:
                output, error = process.communicate()
                pytest.fail(f"fixture exited: {output.decode()} {error.decode()}")
            assert time.monotonic() < deadline
            time.sleep(.02)
        assert len((path / "model-calls").read_text().splitlines()) == 2
        assert len((path / "tool-calls").read_text().splitlines()) == 1
        identity = json.loads((path / "identity.json").read_text())
        process.send_signal(signal.SIGKILL)
        process.communicate(timeout=5)
        assert process.returncode == -signal.SIGKILL
        resumed = child(path, backend, kind, resume_mode)
        output, error = resumed.communicate(timeout=30)
        assert resumed.returncode == 0, f"{output.decode()} {error.decode()}"
        assert len((path / "model-calls").read_text().splitlines()) == 3  # exactly one new input
        assert len((path / "tool-calls").read_text().splitlines()) == 1
        result = json.loads((path / "resumed.json").read_text())
        if kind == "workflow":
            assert result["target_session_id"] != identity["session_id"]
            assert result["reply"] == "manual response"
            original = json.loads((path / f"{identity['session_id']}.json").read_text())
            assert original["session_checkpoint"]["result_saved_turn_id"] == identity["turn_id"]
        else:
            assert result["cron_result"]["turn_id"] == identity["turn_id"]
            assert result["reply"] == "durable recipient result"
            job = json.loads((path / "cron/jobs.json").read_text())["jobs"][0]
            assert job["completed"] == 1 and job["last_result_receipt"] == identity
            assert next((path / "cron/output/recipient-cron").glob("*.md")).read_text() == "durable recipient result"
            original = json.loads((path / f"{identity['session_id']}.json").read_text())
            assert original["record"][-1]["content"] == "manual response"
            assert original["session_checkpoint"]["turn_id"] != identity["turn_id"]
            assert original["session_checkpoint"]["result_saved_turn_id"] == original["session_checkpoint"]["turn_id"]
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)


# --- Merged from test_checkpoint_crash_boundaries.py ---
"""Document durable-result versus unfinished-side-effect SIGKILL boundaries."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from uuid import uuid4

import pytest


# Crashes and cold-starts two real processes across model or tool persistence
# boundaries.
@pytest.mark.slow
@pytest.mark.parametrize('backend', ['sqlite'])
@pytest.mark.parametrize('boundary', ['model', 'tool'])
def test_sigkill_unfinished_native_node_can_resume(tmp_path, backend, boundary):
    env = os.environ.copy()
    env.update(SESSION_CHECKPOINT_ENABLED='true',
               SESSION_CHECKPOINT_SQLITE_PATH=str(tmp_path / 'boundary.sqlite'),
               DETERMINFLOW_WORKFLOW_EXECUTOR_MODE='inline', WORKFLOW_EXECUTOR_MODE='inline')
    helper = Path(__file__).with_name('checkpoint_boundary_process.py')
    command = [sys.executable, str(helper), str(tmp_path), uuid4().hex, boundary]
    child = subprocess.Popen([*command, 'crash'], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 30
        while not (tmp_path / 'ready').exists():
            if child.poll() is not None:
                out, err = child.communicate()
                pytest.fail(f'fixture stopped before boundary: {out.decode()} {err.decode()}')
            assert time.monotonic() < deadline, 'fixture did not reach crash boundary'
            time.sleep(.02)
        child.send_signal(signal.SIGKILL)
        child.communicate(timeout=5)
        assert child.returncode == -signal.SIGKILL
        result = subprocess.run([*command, 'resume'], env=env, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
        outcome = json.loads((tmp_path / 'outcome.json').read_text())
        assert outcome['reply'] == 'recovered final'
        assert outcome['ends'] == 1
        if boundary == 'tool':
            # External effect before native result commit is deliberately NOT
            # promised exactly-once. The unfinished node executes again.
            assert outcome['tools'] == 2
            assert sum(row['type'] == 'tool' for row in outcome['record']) == 1
        else:
            assert not any('partial not checkpointed' in str(row.get('content', '')) for row in outcome['record'])
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=5)
