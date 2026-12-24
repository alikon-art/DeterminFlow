"""Script Library identities accepted at task creation must execute unchanged."""

import asyncio

import src.workflow.script_library as library_module
from src.workflow.definition import NodeExecutionState, WorkflowDef, WorkflowNode
from src.workflow.nodes.base import NodeContext
from src.workflow.nodes.script import ScriptNode
from src.workflow.runtime_guards import RUNTIME_GUARD_KEY, freeze_workflow_runtime_guards
from src.workflow.script_library import ScriptLibraryCatalog


def test_attested_library_script_with_hyphenated_name_can_execute(tmp_path, monkeypatch):
    """脚本库允许 chapter-export，Task 冻结证明通过，运行却用 inline 名称规则拒绝。

    用户选择合法脚本库资源后，任务应正常执行而非报脚本名非法。
    位置：nodes/script.py::_SCRIPT_NAME_RE/ScriptNode.execute；
    script_library.py::_validate；runtime_guards.py::_library_script_attestation。
    """
    library_root = tmp_path / "library"
    entry_dir = library_root / "novel" / "chapter-export"
    entry_dir.mkdir(parents=True)
    (entry_dir / "chapter-export.py").write_text(
        "import sys\nsys.stdout.write('<WF_VAR>artifact:stored</WF_VAR>')\n",
        encoding="utf-8",
    )
    catalog = ScriptLibraryCatalog(library_root)
    monkeypatch.setattr(library_module, "_catalog", catalog)
    definition_data = WorkflowDef(
        workflow_id="wf-library-name",
        nodes=[WorkflowNode(
            id="export",
            node_type="script",
            node_params={
                "script_source": "library",
                "script_type": "python",
                "script_group": "novel",
                "script_name": "chapter-export",
            },
        )],
    ).to_dict()
    freeze_workflow_runtime_guards(
        definition_data,
        workflow_dir=tmp_path / "workflow",
        parameter_values={},
        effective_agent_resolver=lambda *_args, **_kwargs: None,
    )
    definition = WorkflowDef.from_dict(definition_data)
    node = definition.get_node("export")
    attestation = node.node_params[RUNTIME_GUARD_KEY]["library_script_attestation"]
    assert catalog.verify_attestation(attestation) == attestation
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    result = asyncio.run(ScriptNode().execute(NodeContext(
        definition=definition,
        node_def=node,
        node_state=NodeExecutionState(node_id=node.id),
        shared_ws=workspace,
        workflow_id=definition.workflow_id,
        task_id="task-library-name",
    )))

    assert result.status == "success", (
        "已通过脚本库解析和 Task 身份冻结的资源必须可以执行；"
        f"实际错误={result.error}"
    )
    assert result.outputs == {"artifact": "stored"}
