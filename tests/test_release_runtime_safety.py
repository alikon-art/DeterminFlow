from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = Path(__file__).parents[1]


def test_default_mcp_config_is_inert_and_example_is_not_active() -> None:
    active = json.loads(
        (REPO_ROOT / "config/mcp_servers.json").read_text(encoding="utf-8")
    )
    example = json.loads(
        (REPO_ROOT / "config/mcp_servers.example.json").read_text(
            encoding="utf-8"
        )
    )

    assert active == {"mcpServers": {}}
    assert "work-review" in example["mcpServers"]
    assert example["mcpServers"]["work-review"]["command"].startswith(
        "/absolute/path/"
    )
