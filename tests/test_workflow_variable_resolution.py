from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from src.workflow.variable_resolution import (
    resolve_placeholders,
    resolve_workspace_file_path,
)


def _resolve(content, values, variables=None, workspace=""):
    return asyncio.run(
        resolve_placeholders(content, values, variables, str(workspace))
    )


def _write(root, relative, text):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_file_variable_reads_only_inside_workflow_workspace(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "input.txt").write_text("合法输入", encoding="utf-8")
    variables = [{"key": "input_file", "type": "file", "required": True}]

    resolved = asyncio.run(
        resolve_placeholders(
            "内容：{{input_file}}",
            {"input_file": "input.txt"},
            variables,
            str(workspace),
        )
    )

    assert resolved == "内容：合法输入"


def test_scalar_workflow_values_are_safe_placeholder_text():
    resolved = asyncio.run(
        resolve_placeholders(
            "版本={{base_version}}，启用={{enabled}}，备注={{note}}",
            {"base_version": 17, "enabled": False, "note": None},
        )
    )

    assert resolved == "版本=17，启用=false，备注="


def test_scalar_workflow_values_support_nested_references():
    resolved = asyncio.run(
        resolve_placeholders(
            "{{label}}",
            {"base_version": 17, "label": "版本 {{base_version}}"},
        )
    )

    assert resolved == "版本 17"


@pytest.mark.parametrize("target", ("../secret.txt", "/etc/passwd"))
def test_workflow_file_path_rejects_workspace_escape(tmp_path, target):
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    with pytest.raises(ValueError, match="越出 workspace"):
        resolve_workspace_file_path(workspace, target)


def test_workflow_file_path_rejects_symlink_escape(tmp_path):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (workspace / "linked").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="越出 workspace"):
        resolve_workspace_file_path(workspace, "linked/output.json")


def test_workflow_file_path_allows_absolute_path_inside_workspace(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "nested/output.json"

    assert resolve_workspace_file_path(workspace, str(target)) == target.resolve()


def test_direct_file_insertion_keeps_body_placeholders_literal(tmp_path):
    workspace = tmp_path / "workspace"
    body = (
        "loop {{world_file}} {{not_a_variable}} {{language}} "
        "{{secret_file}} {{items[0]}} {{meta.note}} {{_system.task_id}}"
    )
    _write(workspace, "world.md", body)
    _write(workspace, "characters.md", "HERO")
    _write(workspace, "secret.md", "DELETED")
    variables = [
        SimpleNamespace(key="world_file", type="file", required=True),
        SimpleNamespace(key="characters_file", type="file", required=True),
        SimpleNamespace(key="secret_file", type="file", required=False),
    ]
    values = {
        "world_file": "world.md",
        "characters_file": "characters.md",
        "secret_file": "secret.md",
        "language": "中文",
        "items": '["SECRET_ITEM"]',
        "meta": '{"note": "SECRET_NOTE"}',
        "_system.task_id": "task-1",
    }

    resolved = _resolve(
        "{{world_file}}|{{characters_file}}|{{items[0]}}|{{meta.note}}|"
        "{{language}}|{{_system.task_id}}",
        values,
        variables,
        workspace,
    )

    assert resolved == f"{body}|HERO|SECRET_ITEM|SECRET_NOTE|中文|task-1"
    assert "DELETED" not in resolved


def test_textarea_alias_chain_keeps_file_body_literal_and_continues(tmp_path):
    workspace = tmp_path / "workspace"
    body = (
        "正文 {{not_a_variable}} {{secret_file}} {{language}} "
        "{{_system.task_id}} {{items[0]}} {{meta.note}}"
    )
    _write(workspace, "world.md", body)
    _write(workspace, "characters.md", "HERO")
    _write(workspace, "secret.md", "DELETED")
    _write(workspace, "request.md", "REQUEST")
    # page 放在 section、block 之前，别名不能依赖 dict 的遍历顺序。
    values = {
        "page": "{{section}}",
        "section": "{{block}}",
        "block": "W={{world_file}}|C={{characters_file}}|L={{language}}|S={{_system.task_id}}",
        "world_file": "world.md",
        "characters_file": "characters.md",
        "secret_file": "secret.md",
        "request_file": "request.md",
        "language": "中文",
        "_system.task_id": "task-1",
    }
    variables = [
        {"key": key, "type": "file", "required": True}
        for key in ("world_file", "characters_file", "secret_file", "request_file")
    ]

    resolved = _resolve("{{page}}", values, variables, workspace)

    assert resolved == (
        f"W={body}|C=HERO|L=中文|S=task-1"
    )
    assert "DELETED" not in resolved
    assert "REQUEST" not in resolved
    assert "{{characters_file}}" not in resolved


def test_list_and_dict_expressions_read_file_body_as_literal(tmp_path):
    workspace = tmp_path / "workspace"
    _write(workspace, "lines.txt", "keep {{secret_file}}\nsecond line\n")
    _write(workspace, "list.json", '["keep {{secret_file}}", "second json"]')
    _write(
        workspace,
        "dict.json",
        '{"note": "keep {{secret_file}} {{items[0]}}", "name": "N"}',
    )
    _write(workspace, "secret.md", "DELETED")
    variables = [
        {"key": "lines_file", "type": "file", "required": True},
        {"key": "json_list_file", "type": "file", "required": True},
        {"key": "json_dict_file", "type": "file", "required": True},
        {"key": "secret_file", "type": "file", "required": True},
    ]
    values = {
        "lines_file": "lines.txt",
        "json_list_file": "list.json",
        "json_dict_file": "dict.json",
        "secret_file": "secret.md",
        "idx": 1,
        "items": '["SECRET_ITEM"]',
        "language": "中文",
    }

    resolved = _resolve(
        "{{lines_file[0]}}|{{lines_file[idx]}}|{{json_list_file[0]}}|"
        "{{json_dict_file.note}}|{{json_dict_file.name}}|{{json_dict_file.missing}}|"
        "{{language}}",
        values,
        variables,
        workspace,
    )

    assert resolved == (
        "keep {{secret_file}}|second line|keep {{secret_file}}|"
        "keep {{secret_file}} {{items[0]}}|N||中文"
    )
    assert "DELETED" not in resolved
    assert "SECRET_ITEM" not in resolved


def test_collection_values_can_embed_file_body_as_literal(tmp_path):
    workspace = tmp_path / "workspace"
    _write(workspace, "world.md", "keep {{secret_file}}")
    _write(workspace, "secret.md", "DELETED")
    variables = [
        {"key": "world_file", "type": "file", "required": True},
        {"key": "secret_file", "type": "file", "required": True},
    ]
    values = {
        "world_file": "world.md",
        "secret_file": "secret.md",
        "items": '["{{world_file}}"]',
        "meta": '{"note": "{{world_file}}"}',
    }

    assert _resolve("{{items[0]}}", values, variables, workspace) == "keep {{secret_file}}"
    assert _resolve("{{meta.note}}", values, variables, workspace) == "keep {{secret_file}}"


def test_file_body_shield_restores_marker_text_and_placeholders(tmp_path):
    workspace = tmp_path / "workspace"
    marker = "\uE000"
    extended = "\uE000\uE001"
    body = f"{marker}{extended}{{{{name}}}}尾"
    _write(workspace, "world.md", body)
    variables = [{"key": "world_file", "type": "file", "required": True}]
    values = {
        "world_file": "world.md",
        "marker_text": marker,
        "extended_text": extended,
        "name": "OK",
    }

    resolved = _resolve(
        "{{world_file}}|{{marker_text}}|{{extended_text}}|{{name}}",
        values,
        variables,
        workspace,
    )

    assert resolved == f"{body}|{marker}|{extended}|OK"


def test_file_path_template_reads_target_and_keeps_body_literal(tmp_path):
    workspace = tmp_path / "workspace"
    _write(workspace, "{{missing}}/chapters/01.txt", "PATH_BODY {{folder}}")
    variables = [{"key": "input_file", "type": "file", "required": True}]
    values = {
        "input_file": "{{missing}}/{{folder}}/{{book}}.txt",
        "folder": "chapters",
        "book": "01",
    }

    resolved = _resolve(
        "{{input_file}}|{{folder}}",
        values,
        variables,
        workspace,
    )

    assert resolved == "PATH_BODY {{folder}}|chapters"


def test_absolute_file_path_inside_workspace_keeps_body_literal(tmp_path):
    workspace = tmp_path / "workspace"
    target = _write(workspace, "inside.txt", "INSIDE {{secret}}")
    variables = [{"key": "input_file", "type": "file", "required": True}]

    resolved = _resolve(
        "{{input_file}}|{{secret}}",
        {"input_file": str(target), "secret": "NO"},
        variables,
        workspace,
    )

    assert resolved == "INSIDE {{secret}}|NO"


def test_file_variable_without_workspace_keeps_path_template():
    resolved = _resolve(
        "{{input_file}}",
        {"input_file": "{{folder}}/a.txt", "folder": "nested"},
        [{"key": "input_file", "type": "file", "required": True}],
        "",
    )

    assert resolved == "nested/a.txt"


def test_blank_file_path_becomes_empty_even_when_required(tmp_path):
    resolved = _resolve(
        "A[{{input_file}}]B[{{language}}]",
        {"input_file": "   ", "language": "中文"},
        [{"key": "input_file", "type": "file", "required": True}],
        tmp_path,
    )

    assert resolved == "A[]B[中文]"


def test_missing_optional_file_does_not_block_later_variables(tmp_path):
    resolved = _resolve(
        "A={{maybe_file}}|B={{language}}",
        {"maybe_file": "missing.txt", "language": "中文"},
        [{"key": "maybe_file", "type": "file", "required": False}],
        tmp_path,
    )

    assert resolved == "A=|B=中文"


def test_missing_required_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="必填但文件不存在"):
        _resolve(
            "{{input_file}}|{{language}}",
            {"input_file": "missing.txt", "language": "中文"},
            [{"key": "input_file", "type": "file", "required": True}],
            tmp_path,
        )


def test_file_path_rejects_workspace_escape_during_resolution(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    with pytest.raises(ValueError, match="越出 workspace"):
        _resolve(
            "{{input_file}}",
            {"input_file": "../secret.txt"},
            [{"key": "input_file", "type": "file", "required": True}],
            workspace,
        )


def test_plain_file_body_is_not_a_dict(tmp_path):
    workspace = tmp_path / "workspace"
    _write(workspace, "world.md", "plain {{secret}}")

    with pytest.raises(ValueError, match="不是字典类型") as exc_info:
        _resolve(
            "{{world_file.note}}",
            {"world_file": "world.md", "secret": "NO"},
            [{"key": "world_file", "type": "file", "required": True}],
            workspace,
        )

    assert "\uE000" not in str(exc_info.value)


def test_unknown_placeholder_does_not_block_later_known_placeholders():
    assert _resolve(
        "{{label}}|{{language}}",
        {
            "label": "{{missing}} {{language}} {{tail}}",
            "language": "中文",
            "tail": "END",
        },
    ) == "{{missing}} 中文 END|中文"
    assert _resolve(
        "{{missing}} {{language}}",
        {"language": "中文"},
    ) == "{{missing}} 中文"


def test_nested_list_and_dict_values_still_expand():
    assert _resolve(
        "{{items[idx]}}|{{meta.note}}",
        {
            "items": ["版本 {{version}}", "other"],
            "idx": 0,
            "meta": {"note": "版本 {{version}}"},
            "version": 3,
        },
    ) == "版本 3|版本 3"
    assert _resolve(
        "{{items[0]}}",
        {
            "items": '["see {{meta.note}} and {{language}}"]',
            "meta": '{"note": "OK"}',
            "language": "中文",
        },
    ) == "see OK and 中文"


def test_dict_expression_inside_simple_value_is_left_in_place():
    resolved = _resolve(
        "{{label}}",
        {"label": "see {{meta.note}}", "meta": '{"note": "OK"}'},
    )

    assert resolved == "see {{meta.note}}"


def test_cyclic_placeholder_keeps_declared_text():
    assert _resolve("{{a}}", {"a": "{{b}} x", "b": "{{a}} y"}) == "{{b}} x"
    assert _resolve("{{a}}", {"a": "{{a}}"}) == "{{a}}"


def test_nested_placeholder_depth_limit_matches_declared_maximum():
    within = {f"v{index}": f"{{{{v{index + 1}}}}}" for index in range(11)}
    within["v11"] = "END"
    assert _resolve("{{v0}}", within) == "END"

    beyond = {f"v{index}": f"{{{{v{index + 1}}}}}" for index in range(12)}
    beyond["v12"] = "END"
    assert _resolve("{{v0}}", beyond) == "{{v1}}"
