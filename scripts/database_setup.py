#!/usr/bin/env python3
"""Explicitly initialize enabled capabilities in the one configured DF database."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    if argv:
        sys.stderr.write("database_setup.py does not accept arguments; use unified DF configuration\n")
        return 2
    try:
        import src.config as config
        from src.database import get_database_settings

        settings = get_database_settings()
        initialized = []
        # Native format/version ownership stays with the supported native saver.
        if config.SESSION_CHECKPOINT.enabled:
            from src.agent.checkpoint_storage import setup_configured_checkpoint
            asyncio.run(setup_configured_checkpoint())
            initialized.append("native_checkpoints")
        if config.SESSION_INDEX_ENABLED:
            from src.session_index.store import SessionIndexStore
            SessionIndexStore(settings, config.DATA_DIR).initialize()
            initialized.append("session_index")
        sys.stdout.write(json.dumps({"initialized": initialized}) + "\n")
        return 0
    except Exception as error:
        # Driver exceptions may include local paths. Never print them.
        sys.stderr.write(f"DF database setup failed ({type(error).__name__})\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
