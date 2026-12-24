"""Resolve the optional writable directory for Agent config and Plugin overrides."""

from pathlib import Path

from src.environment import get_determinflow_env


def resource_config_dir(config_dir: Path) -> Path:
    override = get_determinflow_env("RESOURCE_CONFIG_DIR")
    return Path(override).expanduser().resolve() if override else config_dir
