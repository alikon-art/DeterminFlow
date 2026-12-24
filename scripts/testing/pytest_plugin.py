"""Collection policy and opt-in worker isolation, without product monkeypatches."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import tempfile

import pytest

from scripts.testing.isolation import worker_environment
from scripts.testing.policy import LAYERS, classify_file
from scripts.testing.diagnostics import PytestDiagnostics


def pytest_addoption(parser):
    parser.addoption("--collection-report", help="Write selected node IDs and markers as JSON")
    parser.addoption("--diagnostics-dir", help="Persist per-worker current nodes and uncaptured stacks")
    parser.addoption("--selected-nodes", help="Require and run the exact node IDs in this JSON manifest")


def _progress(config, phase, nodeid=None):
    diagnostics = getattr(config, "_core_diagnostics", None)
    if diagnostics:
        diagnostics.update(phase, nodeid)


def pytest_collection(session):
    _progress(session.config, "collection")


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    config.addinivalue_line("markers", "mode_matrix: requires the outer off/SQLite checkpoint modes")
    directory = config.getoption("--diagnostics-dir")
    worker = os.environ.get("PYTEST_XDIST_WORKER", "controller")
    config._core_diagnostics = PytestDiagnostics(Path(directory), worker) if directory else None
    if "CORE_TEST_RUN_ROOT" not in os.environ:
        return
    os.environ.update(worker_environment(
        Path(os.environ["CORE_TEST_RUN_ROOT"]), worker, os.environ,
    ))
    tempfile.tempdir = None  # tempfile may have cached the controller's TMPDIR.
    is_controller = not hasattr(config, "workerinput") and bool(
        getattr(config.option, "numprocesses", 0)
    )
    if config.option.collectonly or is_controller:
        return
    _progress(config, "configured")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    root = Path(str(config.rootpath))
    for item in items:
        policy = classify_file(Path(str(item.path)), root)
        explicit_markers = {marker.name for marker in item.iter_markers()}
        explicit_layers = explicit_markers & LAYERS
        if len(explicit_layers) > 1:
            raise pytest.UsageError(f"conflicting test layers: {item.nodeid}")
        if not explicit_layers:
            item.add_marker(getattr(pytest.mark, policy.layer))
        for marker, enabled in (
            ("storage", policy.storage), ("serial", policy.serial), ("release", policy.release),
            ("mode_matrix", policy.mode_matrix or ("storage" in explicit_markers and not policy.reviewed_once)),
        ):
            if enabled:
                item.add_marker(getattr(pytest.mark, marker))

    if manifest := config.getoption("--selected-nodes"):
        wanted = set(json.loads(Path(manifest).read_text()))
        chosen = [item for item in items if item.nodeid in wanted]
        if {item.nodeid for item in chosen} != wanted or len(chosen) != len(wanted):
            raise pytest.UsageError("collected tests do not match the selected node manifest")
    else:
        return
    chosen_ids = {item.nodeid for item in chosen}
    config.hook.pytest_deselected(items=[item for item in items if item.nodeid not in chosen_ids])
    items[:] = chosen


def pytest_collection_finish(session):
    _progress(session.config, "collection_finished")
    value = session.config.getoption("--collection-report")
    if not value or (not session.items and not session.config.option.collectonly):
        return
    path = Path(value)
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker:
        path = path.with_name(f"{path.stem}.{worker}{path.suffix}")
    items = [{"nodeid": item.nodeid, "markers": sorted({
        marker.name for marker in item.iter_markers()
        if marker.name in LAYERS | {"storage", "mode_matrix", "serial", "release", "slow"}
    })} for item in session.items]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "count": len(items), "markers": dict(Counter(
            marker for item in items for marker in item["markers"]
        )), "items": items,
    }, indent=2) + "\n")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item):
    try:
        return (yield)
    finally:
        _progress(item.config, "finished", item.nodeid)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    _progress(item.config, "setup", item.nodeid)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item):
    _progress(item.config, "call", item.nodeid)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_teardown(item):
    _progress(item.config, "teardown", item.nodeid)


def pytest_sessionfinish(session):
    _progress(session.config, "session_finish")


def pytest_unconfigure(config):
    diagnostics = getattr(config, "_core_diagnostics", None)
    if diagnostics:
        diagnostics.close()
