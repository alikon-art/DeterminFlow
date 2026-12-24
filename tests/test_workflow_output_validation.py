from __future__ import annotations

from src.workflow.definition import WorkflowDef, WorkflowNode
from src.workflow.output_validation import validate_agent_output


def test_non_empty_output_validation_rejects_whitespace() -> None:
    result = validate_agent_output(" \n\t", require_non_empty=True)

    assert result.success is False
    assert "最终输出为空" in result.error
    assert result.error_code == "empty_output"


def test_json_field_validation_supports_nested_array_paths() -> None:
    result = validate_agent_output(
        '```json\n{"chapters":[{"body":"正文内容"}]}\n```',
        json_field="chapters.0.body",
        json_field_min_chars=3,
    )

    assert result.success is True


def test_json_field_length_must_be_strictly_greater_than_threshold() -> None:
    result = validate_agent_output(
        '{"body":"一二三"}',
        json_field="body",
        json_field_min_chars=3,
    )

    assert result.success is False
    assert "字数为 3" in result.error
    assert "必须大于 3" in result.error
    assert result.error_code == "json_field_too_short"
    assert result.field_path == "body"


def test_json_field_validation_rejects_missing_and_non_string_values() -> None:
    missing = validate_agent_output(
        '{"title":"章节"}',
        json_field="body",
        json_field_min_chars=1,
    )
    non_string = validate_agent_output(
        '{"body":["正文"]}',
        json_field="body",
        json_field_min_chars=1,
    )

    assert missing.success is False
    assert "缺少字段 'body'" in missing.error
    assert missing.error_code == "json_field_missing"
    assert missing.field_path == "body"
    assert non_string.success is False
    assert "必须是字符串" in non_string.error
    assert non_string.error_code == "json_field_not_string"


def test_agent_output_validation_definition_round_trip_and_validation() -> None:
    node = WorkflowNode.from_dict({
        "id": "writer",
        "node_type": "agent",
        "require_non_empty_output": True,
        "retry_empty_output_in_session": True,
        "json_output_field": "result.body",
        "json_output_field_min_chars": "1000",
    })

    assert node.require_non_empty_output is True
    assert node.retry_empty_output_in_session is True
    assert node.json_output_field_min_chars == 1000
    assert node.to_dict()["json_output_field"] == "result.body"

    invalid = WorkflowDef(
        workflow_id="invalid-output-gate",
        nodes=[WorkflowNode(
            id="writer",
            node_type="agent",
            json_output_field="body",
            json_output_field_min_chars=0,
        )],
    ).validate()
    assert any("字段路径和最小字数必须同时配置" in error for error in invalid)

    legacy_retry = WorkflowDef(
        workflow_id="legacy-output-retry",
        nodes=[WorkflowNode(
            id="writer",
            node_type="agent",
            retry_empty_output_in_session=True,
        )],
    ).validate()
    assert not any("非空输出校验" in error for error in legacy_retry)


# --- Merged from test_workflow_json_output.py ---
import json

from src.workflow.json_output import (
    detect_output_format,
    get_json_policy,
    get_json_retry_count,
    safe_repair_json_text,
    validate_and_format_json,
)


def test_detect_json_output_defaults_from_file_extension():
    assert detect_output_format("cache/character/skeleton.json", {}) == "json"
    assert get_json_policy("cache/character/skeleton.json", {}) == "safe_repair_then_retry"
    assert get_json_retry_count({}) == 1


def test_strip_markdown_fence_and_format_json():
    raw = '```json\n{"a": 1}\n```'
    result = validate_and_format_json(raw)

    assert result.success
    assert json.loads(result.formatted) == {"a": 1}
    assert "strip_markdown_fence" in result.repairs


def test_extract_json_body_from_prefixed_text():
    raw = '以下是结果：\n{"a": 1}\n请查收'
    result = validate_and_format_json(raw)

    assert result.success
    assert json.loads(result.formatted) == {"a": 1}
    assert "extract_json_body" in result.repairs


def test_valid_json_with_chinese_dialogue_quotes_is_not_repaired():
    raw = json.dumps(
        {
            "body": "驼铃声从浓雾中传来。\n\n“你那伤，再拖就废了。”小贩说，“用这个。”",
        },
        ensure_ascii=False,
        indent=2,
    )
    result = validate_and_format_json(raw, repair=True)

    assert result.success
    assert result.repairs == []
    body = json.loads(result.formatted)["body"]
    assert body.count("“") == 2
    assert body.count("”") == 2


def test_normalize_smart_quote_keys_and_remove_trailing_commas():
    raw = '{“a”: 1, “b”: [2,],}'
    result = validate_and_format_json(raw)

    assert result.success
    assert json.loads(result.formatted) == {"a": 1, "b": [2]}
    assert "normalize_quotes" in result.repairs
    assert "remove_trailing_commas" in result.repairs


def test_remove_obvious_orphan_line_without_semantic_merge():
    raw = '''{
  "world_position": {
    "origin_class": "流放者，原为灰烬平原某聚落的猎手",
    "affiliation": "无固定势力",
    "social_role": "独行流放者",
寻者",
    "stance_on_core_conflict": "中立但寻求真相"
  }
}'''
    result = validate_and_format_json(raw)

    assert result.success
    parsed = json.loads(result.formatted)
    assert parsed["world_position"]["social_role"] == "独行流放者"
    assert parsed["world_position"]["stance_on_core_conflict"] == "中立但寻求真相"
    assert "remove_orphan_lines" in result.repairs


def test_unrepairable_json_stays_failed():
    raw = '{"a": }'
    result = validate_and_format_json(raw)

    assert not result.success
    assert result.error


def test_safe_repair_does_not_remove_key_like_lines():
    raw = '{\n  "a": 1,\n  broken: value\n}'
    repaired, repairs = safe_repair_json_text(raw)

    assert "broken: value" in repaired
    assert "remove_orphan_lines" not in repairs
