"""Filesystem namespaces for disposable test processes only."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess


def worker_environment(run_root: Path, worker: str, environ: dict) -> dict[str, str]:
    if not re.fullmatch(r"[a-z0-9_]+", worker):
        raise ValueError("unsafe test worker name")
    path = run_root / worker
    path.mkdir(parents=True, exist_ok=True)
    for name in ("config", "data", "logs", "tmp"):
        (path / name).mkdir(exist_ok=True)
    shutil.copytree(run_root / "seed-config", path / "config", dirs_exist_ok=True)
    if not re.fullmatch(r"[a-f0-9]{12}", environ["CORE_TEST_RUN_ID"]):
        raise ValueError("unsafe test run identity")
    return {
        "DETERMINFLOW_CONFIG_DIR": str(path / "config"),
        "DETERMINFLOW_DATA_DIR": str(path / "data"),
        "DETERMINFLOW_LOGS_DIR": str(path / "logs"),
        "SESSION_CHECKPOINT_SQLITE_PATH": str(path / "data/checkpoints.sqlite"),
        "TMPDIR": str(path / "tmp"),
    }


def seed_configuration(root: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    # Repository defaults are tracked; never copy ignored local credentials.
    tracked = subprocess.check_output(
        ["git", "ls-files", "config/"], cwd=root, text=True,
    ).splitlines()
    for relative in tracked:
        source = root / relative
        if source.suffix != ".json" or not source.is_file():
            continue
        if source.name == "models_config.json":
            continue
        shutil.copyfile(source, destination / source.name)
    (destination / "models_config.json").write_text(json.dumps({"providers": {}}))
    (destination / "mcp_servers.json").write_text(json.dumps({"mcpServers": {}}))
