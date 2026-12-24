from __future__ import annotations

import json
from pathlib import Path

from src.core.token_count import count_text
from src.prompts.manager import PromptManager
from src.prompts.orchestrator import PromptOrchestrator
from src.workflow.tools import create_start_workflow_task_tool


REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPT_CONFIG = REPO_ROOT / "config" / "prompts_config.json"


def _workflow_practice_section() -> dict:
    config = json.loads(PROMPT_CONFIG.read_text(encoding="utf-8"))
    sections = config["agents"]["main"]["sections"]
    matches = [
        section
        for section in sections
        if section["name"] == "workflow_task_practice"
    ]
    assert len(matches) == 1
    return matches[0]


def test_main_prompt_defines_one_chat_only_workflow_task_path() -> None:
    section = _workflow_practice_section()
    content = section["content"]

    assert section["enabled"] is True
    assert section["chat_only"] is True
    assert section["workflow_only"] is False
    assert section["token_estimate"] == count_text(content)
    for required_text in (
        "workflow-guide",
        "create_and_attach_task",
        "workspace_mode=task_isolated",
        "main_takeover=false",
        "workflow_id + task_id",
        "start_workflow_task",
        'get_task_result(..., wait_for="terminal_or_attention", timeout_seconds=null)',
        "attention_required=true",
        "read_task_artifact",
    ):
        assert required_text in content
    assert "不要循环调用 `list_tasks` 或 `get_task_status`" in content


def test_workflow_task_path_is_excluded_from_workflow_main(tmp_path) -> None:
    manager = PromptManager(
        config_file=PROMPT_CONFIG,
        cache_file=tmp_path / "system_prompt.json",
        history_file=tmp_path / "prompt_history.json",
    )
    orchestrator = PromptOrchestrator(manager)

    chat_prompt = orchestrator.build_effective_prompt(
        include_skills=False,
        include_rules=False,
        is_workflow=False,
    )
    workflow_prompt = orchestrator.build_effective_prompt(
        include_skills=False,
        include_rules=False,
        is_workflow=True,
    )

    assert "## Workflow Task 最优执行路径" in chat_prompt
    assert "## Workflow Task 最优执行路径" not in workflow_prompt


def test_start_task_tool_describes_default_auto_flow() -> None:
    tool = create_start_workflow_task_tool(object(), object())

    assert "按 Workflow 拓扑自动执行" in tool.description
    assert "每个节点完成后你需要审批" not in tool.description


# --- Merged from test_main_task_communication_prompt.py ---
import json
from pathlib import Path

from src.core.token_count import count_text
from src.prompts.manager import PromptManager
from src.prompts.orchestrator import PromptOrchestrator


PROMPT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "prompts_config.json"


def test_task_communication_is_enabled_and_scoped_to_interactive_main(tmp_path) -> None:
    config = json.loads(PROMPT_CONFIG.read_text(encoding="utf-8"))
    sections = config["agents"]["main"]["sections"]
    matches = [section for section in sections if section["name"] == "task_communication"]
    assert len(matches) == 1
    section = matches[0]
    assert section["enabled"] is True
    assert section["chat_only"] is True
    assert section["workflow_only"] is False
    assert section["token_estimate"] == count_text(section["content"])

    manager = PromptManager(
        config_file=PROMPT_CONFIG,
        cache_file=tmp_path / "system_prompt.json",
        history_file=tmp_path / "prompt_history.json",
    )
    orchestrator = PromptOrchestrator(manager)
    chat = orchestrator.build_effective_prompt(include_skills=False, include_rules=False)
    workflow = orchestrator.build_effective_prompt(
        include_skills=False, include_rules=False, is_workflow=True,
    )
    subagent = orchestrator.build_sub_agent_prompt(include_skills=False, include_rules=False)
    assert section["content"] in chat
    assert section["content"] not in workflow
    assert section["content"] not in subagent


def test_task_communication_preserves_decisions_and_verified_final_output() -> None:
    config = json.loads(PROMPT_CONFIG.read_text(encoding="utf-8"))
    sections = {section["name"]: section for section in config["agents"]["main"]["sections"]}
    content = sections["task_communication"]["content"]
    for requirement in (
        "直接调用工具",
        "不要在连续工具调用之间逐步播报",
        "必要澄清、授权确认",
        "用户主动询问进度",
        "不绕过审批",
        "最后一条助手正文",
        "不依赖已折叠的中间消息",
        "未完成部分",
        "不得把计划、已启动或工具调用成功当成任务完成",
    ):
        assert requirement in content
    assert "创建后**继续与用户对话**" not in sections["multi_agent"]["content"]


def test_missing_prompt_cache_is_not_an_error_but_a_broken_one_is(tmp_path, caplog) -> None:
    cache_file = tmp_path / "system_prompt.json"
    manager = PromptManager(
        config_file=PROMPT_CONFIG,
        cache_file=cache_file,
        history_file=tmp_path / "prompt_history.json",
    )
    assert manager.get_prompt_text()
    assert "读取缓存失败" not in caplog.text

    cache_file.write_text("{broken", encoding="utf-8")
    assert manager.get_prompt_text() == ""
    assert "读取缓存失败" in caplog.text
