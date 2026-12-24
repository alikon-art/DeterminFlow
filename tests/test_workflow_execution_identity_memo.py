from __future__ import annotations

import os
from copy import deepcopy
from unittest.mock import Mock

import pytest

import src.workflow.script_library as script_library_module
from src.extension_api.registrar import OwnedPath
from src.workflow.runtime_guards import (
    WorkflowRuntimeGuardError,
    build_workflow_execution_identity,
)
from src.workflow.script_library import ScriptLibraryCatalog


def _node(node_id, **params):
    return {
        "id": node_id,
        "node_type": "script",
        "node_params": {
            "script_source": "library",
            "script_group": "novel",
            "script_name": "validate",
            "script_type": "python",
            **params,
        },
    }


def _definition(*nodes, variables=()):
    return {
        "workflow_id": "wf-identity-memo",
        "version": 1,
        "variables": list(variables),
        "nodes": list(nodes),
    }


@pytest.fixture
def library(tmp_path, monkeypatch):
    root = tmp_path / "plugin-library"
    entrypoint = root / "novel" / "validate" / "validate.py"
    entrypoint.parent.mkdir(parents=True)
    entrypoint.write_bytes(b"VALUE = 1\n")
    helper = entrypoint.parent / "helper.py"
    helper.write_bytes(b"HELPER = 1\n")
    revision = {"value": "commit-123:package-sha-456"}
    catalog = ScriptLibraryCatalog(
        tmp_path / "user-library",
        [OwnedPath("novel-workflows", root)],
        owner_revision=lambda _owner: revision["value"],
    )
    monkeypatch.setattr(script_library_module, "_catalog", catalog)
    return catalog, entrypoint, helper, revision


def test_identity_attests_repeated_resolved_references_once_per_call(
    tmp_path, monkeypatch, library,
):
    catalog, *_ = library
    expected = catalog.attest("novel", "validate", "python")
    attest = Mock(wraps=catalog.attest)
    monkeypatch.setattr(catalog, "attest", attest)
    definition = _definition(
        _node("z"),
        _node(
            "a",
            script_group=" {{group}} ",
            script_name="{{name}}",
            script_type=" {{type}} ",
        ),
        variables=[
            {"key": "group", "default": "novel"},
            {"key": "name", "default": "validate"},
            {"key": "type", "default": "python"},
        ],
    )
    original = deepcopy(definition)

    identity = build_workflow_execution_identity(
        definition, workflow_dir=tmp_path,
    )

    attest.assert_called_once_with("novel", "validate", "python")
    assert identity == {
        "schema_version": "workflow_execution_identity.v1",
        "workflow_id": "wf-identity-memo",
        "definition_version": 1,
        "inline_scripts": [],
        "library_scripts": [
            {"node_id": node_id, **expected} for node_id in ("a", "z")
        ],
    }
    assert definition == original
    assert build_workflow_execution_identity(
        definition, workflow_dir=tmp_path,
    ) == identity
    assert attest.call_count == 2


@pytest.mark.parametrize("changed_file", ["entrypoint", "helper"])
def test_identity_rechecks_file_content_between_calls(
    tmp_path, library, changed_file,
):
    _catalog, entrypoint, helper, _revision = library
    path = entrypoint if changed_file == "entrypoint" else helper
    definition = _definition(_node("a"), _node("b"))
    before = build_workflow_execution_identity(
        definition, workflow_dir=tmp_path,
    )
    stat = path.stat()
    path.write_bytes(b"VALUE = 2\n")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    after = build_workflow_execution_identity(
        definition, workflow_dir=tmp_path,
    )

    assert after != before
    for old, new in zip(before["library_scripts"], after["library_scripts"]):
        assert old["files_sha256"] != new["files_sha256"]
        if changed_file == "entrypoint":
            assert old["entrypoint_sha256"] != new["entrypoint_sha256"]
        else:
            assert old["entrypoint_sha256"] == new["entrypoint_sha256"]


def test_identity_does_not_reuse_different_groups_or_names(
    tmp_path, monkeypatch, library,
):
    catalog, entrypoint, *_ = library
    root = entrypoint.parents[2]
    for group, name in (("other", "validate"), ("novel", "prepare")):
        path = root / group / name / f"{name}.py"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"VALUE = 3\n")
    attest = Mock(wraps=catalog.attest)
    monkeypatch.setattr(catalog, "attest", attest)

    identity = build_workflow_execution_identity(
        _definition(
            _node("a"),
            _node("b", script_group="other"),
            _node("c", script_name="prepare"),
            _node("d", script_group="other"),
        ),
        workflow_dir=tmp_path,
    )

    assert [call.args for call in attest.call_args_list] == [
        ("novel", "validate", "python"),
        ("other", "validate", "python"),
        ("novel", "prepare", "python"),
    ]
    assert [(item["group"], item["script_name"]) for item in identity[
        "library_scripts"
    ]] == [
        ("novel", "validate"),
        ("other", "validate"),
        ("novel", "prepare"),
        ("other", "validate"),
    ]


def test_identity_does_not_reuse_different_script_type(
    tmp_path, monkeypatch, library,
):
    catalog, *_ = library
    attest = Mock(wraps=catalog.attest)
    monkeypatch.setattr(catalog, "attest", attest)

    with pytest.raises(
        WorkflowRuntimeGuardError, match="node=bad-type.*类型不匹配",
    ):
        build_workflow_execution_identity(
            _definition(_node("a"), _node("bad-type", script_type="shell")),
            workflow_dir=tmp_path,
        )

    assert [call.args for call in attest.call_args_list] == [
        ("novel", "validate", "python"),
        ("novel", "validate", "shell"),
    ]


def test_identity_copies_nested_attestation_for_each_node(
    tmp_path, monkeypatch, library,
):
    catalog, *_ = library
    attestation = catalog.attest("novel", "validate", "python")
    original = deepcopy(attestation)
    monkeypatch.setattr(catalog, "attest", Mock(return_value=attestation))

    identity = build_workflow_execution_identity(
        _definition(_node("a"), _node("b")), workflow_dir=tmp_path,
    )
    first, second = identity["library_scripts"]
    first["files"][0]["content_sha256"] = "changed"
    first["files"].append({"path": "added.py", "content_sha256": "added"})

    assert second == {"node_id": "b", **original}
    assert attestation == original


@pytest.mark.parametrize("field", ["script_group", "script_name", "script_type"])
def test_identity_validates_every_node_static_reference(
    tmp_path, monkeypatch, library, field,
):
    catalog, *_ = library
    attest = Mock(wraps=catalog.attest)
    monkeypatch.setattr(catalog, "attest", attest)

    with pytest.raises(WorkflowRuntimeGuardError, match=f"动态 {field}"):
        build_workflow_execution_identity(
            _definition(_node("a"), _node("bad", **{field: "{{missing}}"})),
            workflow_dir=tmp_path,
        )

    attest.assert_called_once_with("novel", "validate", "python")


@pytest.mark.parametrize("field", ["script_group", "script_name"])
def test_identity_rejects_incomplete_reference_after_memo_hit(
    tmp_path, library, field,
):
    with pytest.raises(WorkflowRuntimeGuardError, match="引用不完整: node=bad"):
        build_workflow_execution_identity(
            _definition(
                _node("a"), _node("b"), _node("bad", **{field: " "}),
            ),
            workflow_dir=tmp_path,
        )


@pytest.mark.parametrize("invalidated", ["entrypoint", "revision", "symlink"])
def test_identity_does_not_hide_catalog_failure_on_next_call(
    tmp_path, library, invalidated,
):
    _catalog, entrypoint, helper, revision = library
    definition = _definition(_node("a"), _node("b"))
    build_workflow_execution_identity(definition, workflow_dir=tmp_path)
    if invalidated == "revision":
        revision["value"] = ""
    elif invalidated == "entrypoint":
        entrypoint.unlink()
    else:
        helper.unlink()
        helper.symlink_to(entrypoint)

    with pytest.raises(WorkflowRuntimeGuardError, match="无法冻结.*node=a"):
        build_workflow_execution_identity(definition, workflow_dir=tmp_path)


def test_identity_retries_attestation_after_failed_call(
    tmp_path, monkeypatch, library,
):
    catalog, *_ = library
    attestation = catalog.attest("novel", "validate", "python")
    attest = Mock(side_effect=[ValueError("attestation unavailable"), attestation])
    monkeypatch.setattr(catalog, "attest", attest)
    definition = _definition(_node("a"), _node("b"))

    with pytest.raises(WorkflowRuntimeGuardError, match="attestation unavailable"):
        build_workflow_execution_identity(definition, workflow_dir=tmp_path)
    identity = build_workflow_execution_identity(definition, workflow_dir=tmp_path)

    assert attest.call_count == 2
    assert len(identity["library_scripts"]) == 2
