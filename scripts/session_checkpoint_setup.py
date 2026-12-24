#!/usr/bin/env python3
"""Initialize native LangGraph checkpoint tables.

Setup creates the native tables in the configured single SQLite file and enables WAL.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent.checkpoint_storage import (  # noqa: E402
    CheckpointUnavailableError,
    setup_configured_checkpoint,
)


def main(argv: list[str] | None = None) -> int:
    if argv:
        print("session_checkpoint_setup.py 不接受参数", file=sys.stderr)
        return 2
    try:
        asyncio.run(setup_configured_checkpoint())
    except CheckpointUnavailableError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print("session checkpoint native setup completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
