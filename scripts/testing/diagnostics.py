"""Durable pytest progress and stacks independent of capture and final JUnit."""
from __future__ import annotations

import faulthandler
import json
import os
from pathlib import Path
import signal
import threading
import time


class PytestDiagnostics:
    def __init__(self, directory: Path, worker: str, interval: float = 60):
        directory.mkdir(parents=True, exist_ok=True)
        self.progress = (directory / f"{worker}.events.jsonl").open("a", buffering=1)
        self.stacks = (directory / f"{worker}.stacks.log").open("a", buffering=1)
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.state = {"pid": os.getpid(), "worker": worker, "phase": "configure", "nodeid": None}
        self.interval = interval
        # The phase supervisor can request a native stack even when Python's
        # main thread or a C extension cannot service a Python signal handler.
        faulthandler.register(signal.SIGUSR1, file=self.stacks, all_threads=True)
        self.update("configure")
        self.watchdog = threading.Thread(target=self._watch, name="test-diagnostics", daemon=True)
        self.watchdog.start()

    def update(self, phase: str, nodeid: str | None = None) -> None:
        with self.lock:
            self.state.update(phase=phase, nodeid=nodeid, updated_at=time.time())
            self.progress.write(json.dumps(self.state) + "\n")

    def _watch(self) -> None:
        while not self.stopped.wait(self.interval):
            with self.lock:
                self.stacks.write(json.dumps({**self.state, "snapshot_at": time.time()}) + "\n")
                self.stacks.flush()
                faulthandler.dump_traceback(file=self.stacks, all_threads=True)

    def close(self) -> None:
        self.stopped.set()
        self.watchdog.join()
        self.update("closed")
        faulthandler.unregister(signal.SIGUSR1)
        self.progress.close()
        self.stacks.close()


def active_workers(directory: Path) -> list[dict]:
    """Read the last complete event; a killed writer may leave a partial tail."""
    result = []
    for path in sorted(directory.rglob("*.events.jsonl")):
        for line in reversed(path.read_text().splitlines()):
            try:
                state = json.loads(line)
            except ValueError:
                continue
            if state["phase"] != "closed":
                result.append({**state, "progress": str(path),
                               "stacks": str(path.with_name(path.name.replace(".events.jsonl", ".stacks.log")))})
            break
    return result
