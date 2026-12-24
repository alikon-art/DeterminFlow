"""Frozen Script Library parameter resolution must agree with execution."""

import asyncio

from test_workflow_execution_identity_memo import library

from src.workflow.definition import NodeExecutionState, WorkflowDef, WorkflowNode, WorkflowVariable
from src.workflow.nodes.base import NodeContext
from src.workflow.nodes.script import ScriptNode
from src.workflow.runtime_guards import RUNTIME_GUARD_KEY, freeze_workflow_runtime_guards


def test_frozen_library_group_parameter_resolves_to_same_resource_at_execution(tmp_path, library):
    """Task 创建用 group=novel 冻结 {{group}}/validate，执行时仍将占位符传给目录解析。

    用户合法的参数化脚本库引用不应在执行阶段失败。
    位置：runtime_guards.py::_library_script_attestation 解析静态值；
    nodes/script.py::ScriptNode.execute 只展开 argv，未展开 script_group。
    """
    catalog, *_ = library
    data = WorkflowDef(
        workflow_id="wf-library-reference",
        variables=[WorkflowVariable(key="group", name="分组", default="novel")],
        nodes=[WorkflowNode(
            id="validate",
            node_type="script",
            node_params={
                "script_source": "library",
                "script_group": "{{group}}",
                "script_name": "validate",
                "script_type": "python",
            },
        )],
    ).to_dict()
    freeze_workflow_runtime_guards(
        data,
        workflow_dir=tmp_path / "workflow",
        parameter_values={"group": "novel"},
        effective_agent_resolver=lambda *_args, **_kwargs: None,
    )
    definition = WorkflowDef.from_dict(data)
    node = definition.get_node("validate")
    attestation = node.node_params[RUNTIME_GUARD_KEY]["library_script_attestation"]
    assert attestation["group"] == "novel"
    assert catalog.verify_attestation(attestation) == attestation

    result = asyncio.run(ScriptNode().execute(NodeContext(
        definition=definition,
        node_def=node,
        node_state=NodeExecutionState(node_id=node.id),
        parameter_values={"group": "novel"},
        shared_ws=tmp_path,
        workflow_id=definition.workflow_id,
        task_id="task-library-reference",
    )))

    assert result.status == "success", (
        "执行应使用 Task 已解析且已冻结的脚本库身份；"
        f"冻结分组={attestation['group']}，实际错误={result.error}"
    )
