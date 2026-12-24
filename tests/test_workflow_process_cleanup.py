"""A-12 real Task.stop, branch cancellation and Executor SIGKILL paths."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

import pytest

from src.core.process_groups import process_identity, process_snapshot
from src.workflow.manager import WorkflowManager
from test_owned_process_cleanup import evidence, running, tree_rows, wait_until


_spec = importlib.util.spec_from_file_location(
    "a12_executor_harness", Path(__file__).with_name("workflow_executor_pool_harness.py"),
)
_harness = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _harness
_spec.loader.exec_module(_harness)
FIXTURE = Path(__file__).with_name("process_tree_fixture.py")
pytestmark = pytest.mark.skipif(os.name == "nt", reason="Linux/macOS process integration")


class ScriptOnlySessions:
    """Inline Script Tasks do not invoke this bookkeeping Main's model."""
    def __init__(self):
        self.sessions = {}

    async def init_workflow_main(self, **arguments):
        async def save(*_args, **_kwargs):
            return None
        session = SimpleNamespace(session_id=arguments["task_id"], status="running", async_save=save)
        self.sessions[session.session_id] = session
        return session


def install_workflow(manager, runtime, *, parallel=False):
    workflow_id = "a12-real-tree"
    names = ["a", "b"] if parallel else ["hold"]
    definition = {"workflow_id": workflow_id, "name": "A12 synthetic trees",
                  "nodes": [{"id": name, "node_type": "script", "node_params": {
                      "script_source": "inline", "script_type": "python",
                      "script_name": name, "timeout": "180",
                  }} for name in names], "edges": []}
    if parallel:
        definition["gateways"] = [
            {"id": "fork", "gateway_type": "parallel", "converge_gateway_id": "join"},
            {"id": "join", "gateway_type": "converge"},
        ]
        definition["edges"] = [{"source": "__start__", "target": "fork"},
                               {"source": "join", "target": "__end__"}] + [
            edge for name in names for edge in (
                {"source": "fork", "target": name}, {"source": name, "target": "join"},
            )
        ]
    assert "definition" in manager.create_workflow(definition)
    script_dir = runtime.workflows_dir / workflow_id / "script"
    script_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        source = (
            "import os, runpy, sys\nfrom pathlib import Path\n"
            f"root = Path(os.environ['DETERMINFLOW_HOLD_DIR']) / os.environ['TASK_ID'] / {name!r}\n"
            f"sys.argv = [{str(FIXTURE)!r}, '--pid-file', str(root / 'pids'), '--release', str(root / 'release'), '--ignore-term']\n"
            f"runpy.run_path({str(FIXTURE)!r}, run_name='__main__')\n"
        )
        (script_dir / f"{name}.py").write_text(source)
    return workflow_id, names


def task_rows(runtime, task_id, names):
    return [row for name in names for row in tree_rows(runtime.hold_dir / task_id / name / "pids")]


def release(runtime, task_id, names):
    for name in names:
        root = runtime.hold_dir / task_id / name
        root.mkdir(parents=True, exist_ok=True)
        (root / "release").touch()


async def task_ready(runtime, task_id, names):
    started = time.monotonic()
    try:
        await wait_until(lambda: len(task_rows(runtime, task_id, names)) == 4 * len(names), timeout=90)
    except AssertionError as error:
        counts = {name: len(task_rows(runtime, task_id, [name])) for name in names}
        raise AssertionError(f"Synthetic tree warm-up incomplete: counts={counts}") from error
    path = os.environ.get("A12_EVIDENCE_PATH")
    if path:
        with open(path, "a") as output:
            output.write(json.dumps({"case": "tree-warmup", "platform": sys.platform,
                                     "elapsed_seconds": round(time.monotonic() - started, 3),
                                     "observed_processes": len(task_rows(runtime, task_id, names))}) + "\n")
    return task_rows(runtime, task_id, names)


def task_status(manager, workflow_id, task_id):
    task = manager._load_task(workflow_id, task_id)
    return task.status if task else None


# Uses real descendant processes to prove stopping an inline task preserves
# unrelated owners.
@pytest.mark.slow
@pytest.mark.parametrize("parallel", [False, True])
def test_actual_inline_task_stop_cleans_only_its_tree(tmp_path, monkeypatch, parallel):
    import src.core.llm_client as llm_client
    monkeypatch.setattr(llm_client, "create_llm", lambda **_kwargs: None)
    runtime = _harness.isolate_executor_runtime(tmp_path, monkeypatch)
    async def scenario():
        manager = WorkflowManager(ScriptOnlySessions())
        workflow_id, names = install_workflow(manager, runtime, parallel=parallel)
        task_ids = [manager.create_task(workflow_id)["task_id"] for _ in range(2)]
        try:
            for task_id in task_ids:
                assert (await manager.run_task(workflow_id, task_id))["success"]
            victim = await task_ready(runtime, task_ids[0], names)
            sibling = await task_ready(runtime, task_ids[1], names)
            started = time.monotonic()
            assert (await manager.stop_task(workflow_id, task_ids[0]))["success"]
            evidence(f"Task.stop-inline-parallel={parallel}", time.monotonic() - started, victim,
                     sibling_running=len(running(sibling)))
            assert task_status(manager, workflow_id, task_ids[0]) == "stopped"
            assert len(running(sibling)) == len(sibling)
            release(runtime, task_ids[1], names)
            await wait_until(lambda: task_status(manager, workflow_id, task_ids[1]) == "completed")
        finally:
            for task_id in task_ids:
                release(runtime, task_id, names)
                await manager.stop_task(workflow_id, task_id)
    asyncio.run(scenario())


# Uses live sibling process trees to verify cancellation remains scoped to one
# branch.
@pytest.mark.slow
def test_one_parallel_branch_cancel_preserves_the_running_sibling(tmp_path, monkeypatch):
    import src.core.llm_client as llm_client
    monkeypatch.setattr(llm_client, "create_llm", lambda **_kwargs: None)
    runtime = _harness.isolate_executor_runtime(tmp_path, monkeypatch)
    async def scenario():
        manager = WorkflowManager(ScriptOnlySessions())
        workflow_id, names = install_workflow(manager, runtime, parallel=True)
        task_id = manager.create_task(workflow_id)["task_id"]
        branch_tasks = {}
        original = manager._engine._execute_node_sequence
        async def observe_branch(**arguments):
            branch_tasks[arguments["node_ids"][0]] = asyncio.current_task()
            return await original(**arguments)
        monkeypatch.setattr(manager._engine, "_execute_node_sequence", observe_branch)
        try:
            assert (await manager.run_task(workflow_id, task_id))["success"]
            await task_ready(runtime, task_id, names)
            victim = task_rows(runtime, task_id, ["a"])
            sibling = task_rows(runtime, task_id, ["b"])
            started = time.monotonic()
            branch_tasks["a"].cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(branch_tasks["a"]), 15)
            evidence("single-parallel-branch-cancel", time.monotonic() - started, victim,
                     sibling_running=len(running(sibling)))
            assert len(running(sibling)) == 4
            release(runtime, task_id, ["b"])
            await wait_until(lambda: task_status(manager, workflow_id, task_id) == "failed")
            assert manager._load_task(workflow_id, task_id).node_states["b"].status == "completed"
        finally:
            release(runtime, task_id, names)
            await manager.stop_task(workflow_id, task_id)
    asyncio.run(scenario())


# Real controller, two owners and SIGKILL are required to prove sibling
# isolation.
@pytest.mark.slow
def test_actual_process_task_stop_and_executor_sigkill_preserve_other_owners(tmp_path, monkeypatch):
    runtime = _harness.isolate_executor_runtime(tmp_path, monkeypatch)
    monkeypatch.setenv("DETERMINFLOW_MODELS_CONFIG_FILE", str(runtime.config_dir / "models_config.json"))
    async def scenario():
        pool = None
        manager = _harness.controller_manager()
        workflow_id, names = install_workflow(manager, runtime)
        task_ids = []
        try:
            pool = await _harness.start_real_pool(runtime, executor_count=2)
            manager.attach_execution_delegate(pool)
            old_pids = dict(pool.member_pids)
            task_ids = [manager.create_task(workflow_id)["task_id"] for _ in range(3)]
            for task_id in task_ids:
                assert (await manager.run_task(workflow_id, task_id))["success"]
            rows = [await task_ready(runtime, task_id, names) for task_id in task_ids]
            tasks = [manager._load_task(workflow_id, task_id) for task_id in task_ids]
            assert tasks[0].executor_id == tasks[2].executor_id != tasks[1].executor_id
            for task, tree in zip(tasks, rows):
                assert {row["sid"] for row in tree} == {old_pids[task.executor_id]}
                assert tree[0]["pgid"] == tree[0]["pid"] != old_pids[task.executor_id]
            started = time.monotonic()
            assert (await manager.stop_task(workflow_id, task_ids[0]))["success"]
            evidence("Task.stop-process", time.monotonic() - started, rows[0],
                     same_executor_sibling_running=len(running(rows[2])), other_executor_running=len(running(rows[1])))
            assert len(running(rows[1])) == len(running(rows[2])) == 4
            victim_id = tasks[2].executor_id
            victim_sid = old_pids[victim_id]
            started = time.monotonic()
            os.kill(victim_sid, signal.SIGKILL)
            await wait_until(lambda: not running(rows[2]), timeout=15)
            evidence("Executor-SIGKILL-old-SID", time.monotonic() - started, rows[2],
                     other_executor_running=len(running(rows[1])))
            assert not [info for info in process_snapshot() if info.session_id == victim_sid and not info.zombie]
            await wait_until(lambda: pool.member_pids.get(victim_id) not in {None, victim_sid}
                             and pool.supervisor_for(victim_id).is_ready,
                             timeout=_harness.RESTART_WAIT_TIMEOUT)
            assert (await pool.client_for(victim_id).call("ping"))["pid"] == pool.member_pids[victim_id]
            assert len(running(rows[1])) == 4
            assert pool.member_pids[tasks[1].executor_id] == old_pids[tasks[1].executor_id]
            release(runtime, task_ids[1], names)
            await wait_until(lambda: task_status(manager, workflow_id, task_ids[1]) == "completed")
            # Exercise fresh Script Tasks after restart, including the new owner.
            new_ids = [manager.create_task(workflow_id)["task_id"] for _ in range(2)]
            task_ids.extend(new_ids)
            for task_id in new_ids:
                release(runtime, task_id, names)
                assert (await manager.run_task(workflow_id, task_id))["success"]
            for task_id in new_ids:
                await wait_until(lambda task_id=task_id: task_status(manager, workflow_id, task_id) == "completed", timeout=30)
            assert victim_id in {manager._load_task(workflow_id, task_id).executor_id for task_id in new_ids}
        finally:
            for task_id in task_ids:
                release(runtime, task_id, names)
            if pool:
                await pool.stop()
            for task_id in task_ids:
                assert not running(task_rows(runtime, task_id, names))
    asyncio.run(scenario())
