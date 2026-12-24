"""为热会话和索引中的冷会话提供一致的委托运行时描述。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.cli_agent.session_factory import session_runtime_info
from src.session_runtime.availability import registry_for_manager
from src.session_runtime.launch import launch_directory

logger = logging.getLogger(__name__)


def hydrate_delegate_metadata(catalog: Any, sessions_dir: Path) -> None:
    # 启动目录只提供候选 ID。会话文件仍是运行时身份的唯一来源。
    root = launch_directory("_").parent
    try:
        for child in root.iterdir():
            if catalog.get(child.name) is not None and not child.is_symlink() and child.is_dir():
                catalog.refresh(sessions_dir, child.name)
    except FileNotFoundError:
        pass
    except OSError:
        logger.warning("无法读取委托会话启动目录: %s", root, exc_info=True)


def describe_delegate_summaries(manager: Any, summaries: dict[str, dict]) -> list[dict]:
    registry = registry_for_manager(manager)
    visible = [summary for summary in summaries.values() if not summary.get("_checkpoint_restricted")]
    for summary in visible:
        if summary.get("runtime_kind", "native") == "native":
            continue
        session_id = summary["session_id"]
        session = manager.sessions.get(session_id) or manager._session_catalog.get(session_id)
        summary["runtime"] = session_runtime_info(session, registry=registry, include_takeover=False)
    return visible
