"""Allowlists for host filesystem and process imports/calls inside src/tools/.

Keys are ``(relative path, qualified function, trigger symbol)``.
Values are allowed counts. Counts may only decrease, and a key belongs to
only one table.
"""

from __future__ import annotations

# Platform-owned configuration or metadata I/O that does not touch a session workspace.
RECOGNIZED: dict[tuple[str, str, str], int] = {
    # ToolRegistry atomically replaces the platform tool_groups_config.json file via os.replace.
    ("src/tools/registry.py", "<module>", "import os"): 1,
    # ToolRegistry resolves the platform tool_groups_config.json path with pathlib.Path.
    ("src/tools/registry.py", "<module>", "import pathlib"): 1,
    # ToolRegistry reads the platform tool_groups_config.json file on startup.
    ("src/tools/registry.py", "ToolRegistry._load_groups_config", "open"): 1,
    # ToolRegistry writes the platform tool_groups_config.json temp file during config persistence.
    ("src/tools/registry.py", "ToolRegistry._save_config", "open"): 1,
}

# Existing session-workspace filesystem or process accesses in src/tools/ not yet migrated.
FROZEN: dict[tuple[str, str, str], int] = {}
