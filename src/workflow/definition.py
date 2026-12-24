"""
工作流数据模型定义

定义 WorkflowNode、WorkflowEdge、WorkflowDef、WorkflowTask 等核心数据结构，
用于工作流定义持久化和运行时状态管理。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

from .model_utils import _generate_id, _now_iso
from .failure_policy import (
    MAX_AUTO_RETRY_COUNT,
    MAX_AUTO_RETRY_INTERVAL_SECONDS,
)
from .output_validation import (
    MAX_JSON_FIELD_MIN_CHARS,
    is_valid_json_field_path,
)
from .runtime_models import (
    NodeExecutionState,
    WorkflowTask,
)
from .variable_resolution import (
    _PLACEHOLDER_RE,
    _try_parse_json,
    parse_loop_expression,
    resolve_placeholders,
)
from .definition_plan import WorkflowDefPlanMixin, _is_integer_in_range


def _coerce_integer_setting(value: Any, *, default: int) -> Any:
    """兼容历史 JSON 中的数字字符串，同时保留非法值供 validate 报错。"""
    if value is None:
        return default
    if isinstance(value, bool) or isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped and stripped.lstrip("+-").isdigit():
            return int(stripped)
    return value


def _coerce_optional_integer_setting(value: Any, *, default: int) -> Any:
    """把缺失或空白配置归一到默认值，其余值交给统一校验。"""
    if isinstance(value, str) and not value.strip():
        return default
    return _coerce_integer_setting(value, default=default)




# ============================================================
# 执行方案数据模型
# ============================================================

@dataclass
class ExecutionScheme:
    """工作流执行方案 — 保存一组选中的节点，用于快捷复用节点选择。"""
    id: str = field(default_factory=lambda: _generate_id("scheme"))
    name: str = ""                              # 方案名称
    selected_node_ids: list[str] = field(default_factory=list)  # 选中的节点 ID 列表
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ExecutionScheme":
        return cls(
            id=data.get("id", _generate_id("scheme")),
            name=data.get("name", ""),
            selected_node_ids=data.get("selected_node_ids", []),
            created_at=data.get("created_at", _now_iso()),
            updated_at=data.get("updated_at", _now_iso()),
        )


# ============================================================
# 工作流定义模型
# ============================================================

@dataclass
class WorkflowNode:
    """单个工作流节点的定义。"""
    id: str = field(default_factory=_generate_id)
    label: str = ""                              # 节点显示名称
    node_type: str = "agent"                     # 节点类型："agent" / "approval"（参照 bk-sops 插件体系）
    agent_type: str = "subagent"                  # 引用 agents_config.json 中的类型（仅 node_type="agent" 时有效）
    system_prompt_template: str = ""             # 注入 system prompt 的补充指令（custom_prompt）
    first_message: str = ""                      # 首条任务消息（task_description）
    position: dict[str, float] = field(default_factory=lambda: {"x": 0, "y": 0})
    var_bindings: dict[str, dict] = field(default_factory=dict)  # 字段→全局变量绑定 {field: {original_value: str, var_key: str}}
    node_params: dict[str, Any] = field(default_factory=dict)    # 节点类型特有参数（支持嵌套 JSON 值）
    auto_flow: bool = False                     # 自动流转：LLM 输出完成即视为成功（Agent 节点专属）
    enable_complete_node_task: bool = True      # 是否注入 complete_node_task 工具
    output_variable: str = ""                   # 输出变量 key：Agent 最后一轮回复文本写入此变量
    enable_reject_upstream: bool = False        # 是否注入 reject_upstream 工具（允许下游拒绝上游产出）
    max_reject_count: int = 3                   # 历史兼容字段；新调度只使用节点失败策略
    save_output_to_file: bool = False           # 是否将LLM最后输出保存到文件
    output_file_path: str = ""                  # 保存路径（仅限 workspace 内，支持相对路径/{{key}}占位符）
    require_non_empty_output: bool = False      # 是否要求最后一条 LLM 输出非空
    retry_empty_output_in_session: bool = False # 历史兼容字段；新调度直接判定当前 attempt 失败
    json_output_field: str = ""                 # 要求最小字数的 JSON 字符串字段路径
    json_output_field_min_chars: int = 0        # JSON 字段字数必须严格大于此值（0=关闭）
    output_repair_max_count: int = 1            # 下游打回后每个 attempt 的原会话修正次数，0=关闭
    disable_compression: bool = False           # 不启用压缩：不摘要、不截断，超过模型窗口时节点直接失败
    model_override: str = ""                    # 模型覆盖（格式 "provider_id:model_name"，空则使用 agent 类型默认模型，支持 {{key}} 占位符）
    sub_workflow_id: str | None = None          # 引用的子流程模板 ID（node_type="subprocess" 时有效）
    sub_scheme_id: str | None = None            # 子流程使用的执行方案 ID（空=全部执行，node_type="subprocess" 时有效）
    sub_workflow_params: dict[str, dict] = field(default_factory=dict)  # {var_key: {value, use_default}}
    fail_auto_skip: bool = False                # 开启后节点执行失败自动跳过，继续下一节点
    auto_retry_count: int = 0                   # 首次失败后的自动重试次数
    auto_retry_interval_seconds: int = 0        # 自动重试固定间隔（秒）

    def to_dict(self) -> dict:
        d = asdict(self)
        # 移除 None 值的可选字段，保持 JSON 简洁
        if d.get("sub_workflow_id") is None:
            d.pop("sub_workflow_id", None)
        if d.get("sub_scheme_id") is None:
            d.pop("sub_scheme_id", None)
        # 移除空字符串的可选字段
        if not d.get("model_override"):
            d.pop("model_override", None)
        # 兼容旧定义，但不再写入已停用的历史开关。
        d.pop("max_reject_count", None)
        d.pop("retry_empty_output_in_session", None)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "WorkflowNode":
        raw_bindings = data.get("var_bindings", {})
        bindings: dict[str, dict] = {}
        for field, binding in raw_bindings.items():
            if isinstance(binding, dict):
                b = dict(binding)
                if "var_key" not in b:
                    b["var_key"] = f"{data.get('id', '')}_{field}"
                bindings[field] = b
        return cls(
            id=data.get("id", _generate_id()),
            label=data.get("label", ""),
            node_type=data.get("node_type", "agent"),  # 无 node_type 的旧数据视为 agent
            agent_type=data.get("agent_type", "default"),
            system_prompt_template=data.get("system_prompt_template", ""),
            first_message=data.get("first_message", ""),
            position=data.get("position", {"x": 0, "y": 0}),
            var_bindings=bindings,
            node_params=data.get("node_params", {}),
            auto_flow=data.get("auto_flow", False),
            enable_complete_node_task=data.get("enable_complete_node_task", True),
            output_variable=data.get("output_variable", ""),
            enable_reject_upstream=data.get("enable_reject_upstream", False),
            max_reject_count=int(data.get("max_reject_count", 3)),
            save_output_to_file=data.get("save_output_to_file", False),
            output_file_path=data.get("output_file_path", ""),
            require_non_empty_output=data.get("require_non_empty_output", False),
            retry_empty_output_in_session=data.get(
                "retry_empty_output_in_session", False,
            ),
            json_output_field=data.get("json_output_field", ""),
            json_output_field_min_chars=_coerce_integer_setting(
                data.get("json_output_field_min_chars", 0),
                default=0,
            ),
            output_repair_max_count=_coerce_optional_integer_setting(
                data.get("output_repair_max_count", 1),
                default=1,
            ),
            disable_compression=data.get("disable_compression", False),
            model_override=data.get("model_override", ""),
            sub_workflow_id=data.get("sub_workflow_id"),
            sub_scheme_id=data.get("sub_scheme_id"),
            sub_workflow_params=data.get("sub_workflow_params", {}),
            auto_retry_count=_coerce_integer_setting(
                data.get("auto_retry_count", 0),
                default=0,
            ),
            auto_retry_interval_seconds=_coerce_integer_setting(
                data.get("auto_retry_interval_seconds", 0),
                default=0,
            ),
            fail_auto_skip=data.get("fail_auto_skip", False),
        )


@dataclass
class WorkflowEdge:
    """两个节点之间的有向边。"""
    id: str = field(default_factory=lambda: _generate_id("edge"))
    source: str = ""   # 上游节点 ID
    target: str = ""   # 下游节点 ID
    condition: dict | None = None  # 仅条件网关的出边携带
    # condition = {"expression": "{{score}} > 80", "label": "高分", "is_default": False}

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: v for k, v in d.items() if v is not None}

    @classmethod
    def from_dict(cls, data: dict) -> "WorkflowEdge":
        return cls(
            id=data.get("id", _generate_id("edge")),
            source=data.get("source", ""),
            target=data.get("target", ""),
            condition=data.get("condition"),
        )


@dataclass
class WorkflowGateway:
    """工作流网关节点 — 独立于可执行节点的引擎级并行控制原语。

    不通过 NodeRegistry 驱动执行，由引擎直接调度。
    循环网关的循环语义通过出边条件表达式定义（for item in list / for i in range(N)）。
    """
    id: str = field(default_factory=lambda: _generate_id("gw"))
    gateway_type: str = "parallel"        # "parallel" | "converge" | "condition" | "loop"
    label: str = ""                        # 展示名（默认 "并行网关" / "汇聚网关"）
    position: dict[str, float] = field(default_factory=lambda: {"x": 0, "y": 0})
    converge_gateway_id: str | None = None  # 仅 parallel 有值，指向配对汇聚网关

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "WorkflowGateway":
        return cls(
            id=data.get("id", _generate_id("gw")),
            gateway_type=data.get("gateway_type", "parallel"),
            label=data.get("label", ""),
            position=data.get("position", {"x": 0, "y": 0}),
            converge_gateway_id=data.get("converge_gateway_id"),
        )


@dataclass
class WorkflowVariable:
    """工作流参数变量定义 — 参照 bk-sops 的全局变量设计。

    变量定义属于工作流模板级（WorkflowDef），四种来源：
    - input: 用户填参变量，在填参页面可编辑（text/textarea/select/file）
    - output: 节点产出变量，运行时自动填充，填参页面只读
    """
    key: str = ""                                  # 唯一标识（用于 {{key}} 占位符引用）
    name: str = ""                                 # 前端展示名
    type: str = "text"                             # "text" | "textarea" | "select" | "file" | "list" | "dict"
    default: str = ""                              # 默认值
    required: bool = False                         # 是否必填
    description: str = ""                          # 变量说明
    options: list[dict] = field(default_factory=list)  # select 类型选项：[{"name":"展示","value":"填充值"}]
    source_type: str = "input"                     # "input" | "output" — 变量来源
    source_node_id: str = ""                       # 输出变量时标记来源节点 ID
    hidden: bool = False                           # 是否隐藏（填参页面默认折叠）

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "WorkflowVariable":
        return cls(
            key=data.get("key", ""),
            name=data.get("name", ""),
            type=data.get("type", "text"),
            default=data.get("default", ""),
            required=data.get("required", False),
            description=data.get("description", ""),
            options=data.get("options", []),
            source_type=data.get("source_type", "input"),
            source_node_id=data.get("source_node_id", ""),
            hidden=data.get("hidden", False),
        )


@dataclass
class WorkflowDef(WorkflowDefPlanMixin):
    """完整的工作流定义。"""
    workflow_id: str = field(default_factory=lambda: _generate_id("wf"))
    name: str = ""
    version: int = 1
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)
    nodes: list[WorkflowNode] = field(default_factory=list)
    edges: list[WorkflowEdge] = field(default_factory=list)
    variables: list[WorkflowVariable] = field(default_factory=list)
    gateways: list[WorkflowGateway] = field(default_factory=list)
    execution_schemes: list[ExecutionScheme] = field(default_factory=list)
    http_execution_policy: str = "public"
    start_position: dict[str, float] = field(default_factory=lambda: {"x": 300, "y": 50})
    end_position: dict[str, float] = field(default_factory=lambda: {"x": 300, "y": 550})

    @staticmethod
    def _find_convergence_node(
        edges: list, branch_targets: list[str], end_node: str = "__end__"
    ) -> str | None:
        """BFS 从所有分支目标出发，找到第一个共同可达节点（汇合点）。

        用于条件网关：确定所有分支会在哪里重新汇合。
        如果所有分支都至少能到 end_node，返回 end_node；否则返回 None。
        """
        if len(branch_targets) < 2:
            return end_node

        # 构建邻接表
        adj: dict[str, list[str]] = {}
        for e in edges:
            adj.setdefault(e.source, []).append(e.target)

        # BFS 从每个分支目标出发，收集可达集合（含 end_node）
        reachable_sets: list[set[str]] = []
        for target in branch_targets:
            reachable: set[str] = set()
            queue = [target]
            visited: set[str] = set()
            while queue:
                curr = queue.pop(0)
                if curr in visited:
                    continue
                visited.add(curr)
                reachable.add(curr)
                for t in adj.get(curr, []):
                    if t not in visited:
                        queue.append(t)
            reachable_sets.append(reachable)

        # 取交集
        common = reachable_sets[0].copy()
        for rs in reachable_sets[1:]:
            common &= rs

        if not common:
            return end_node

        # 从第一个分支目标 BFS，返回第一个在 common 中的节点（不含分支目标自身）
        queue = [branch_targets[0]]
        visited = set()
        while queue:
            curr = queue.pop(0)
            if curr in visited:
                continue
            visited.add(curr)
            if curr in common and curr not in branch_targets:
                return curr
            for t in adj.get(curr, []):
                if t not in visited:
                    queue.append(t)
        return end_node

    @staticmethod
    def _collect_branch_nodes(
        edges: list, node_ids: set[str],
        start_node: str, convergence_node: str,
    ) -> set[str]:
        """BFS 从 start_node 出发，收集直到 convergence_node（不含）之间的可执行节点。

        node_ids: 所有真实可执行节点的 ID 集合（排除网关等）。
        """
        adj: dict[str, list[str]] = {}
        for e in edges:
            adj.setdefault(e.source, []).append(e.target)

        result: set[str] = set()
        queue = [start_node]
        visited: set[str] = set()
        while queue:
            curr = queue.pop(0)
            if curr in visited or curr == convergence_node:
                continue
            visited.add(curr)
            if curr in node_ids:
                result.add(curr)
            for t in adj.get(curr, []):
                if t not in visited and t != convergence_node:
                    queue.append(t)
        return result

    def to_dict(self) -> dict:
        return {
            "workflow_id": self.workflow_id,
            "name": self.name,
            "version": self.version,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "variables": [v.to_dict() for v in self.variables],
            "gateways": [g.to_dict() for g in self.gateways],
            "execution_schemes": [s.to_dict() for s in self.execution_schemes],
            "http_execution_policy": self.http_execution_policy,
            "start_position": self.start_position,
            "end_position": self.end_position,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "WorkflowDef":
        nodes = [WorkflowNode.from_dict(n) for n in data.get("nodes", [])]
        edges = [WorkflowEdge.from_dict(e) for e in data.get("edges", [])]
        variables = [WorkflowVariable.from_dict(v) for v in data.get("variables", [])]
        gateways = [WorkflowGateway.from_dict(g) for g in data.get("gateways", [])]
        execution_schemes = [ExecutionScheme.from_dict(s) for s in data.get("execution_schemes", [])]
        raw_version = data.get("version", 1)
        try:
            version = int(raw_version)
        except (ValueError, TypeError):
            version = int(float(raw_version)) if isinstance(raw_version, str) else 1
        instance = cls(
            workflow_id=data.get("workflow_id", _generate_id("wf")),
            name=data.get("name", ""),
            version=version,
            created_at=data.get("created_at", _now_iso()),
            updated_at=data.get("updated_at", _now_iso()),
            nodes=nodes,
            edges=edges,
            variables=variables,
            gateways=gateways,
            execution_schemes=execution_schemes,
            http_execution_policy=str(
                data.get("http_execution_policy") or "public"
            ),
            start_position=data.get("start_position", {"x": 300, "y": 50}),
            end_position=data.get("end_position", {"x": 300, "y": 550}),
        )
        instance._rebuild_caches()
        return instance

    def bump_version(self):
        """版本号递增。"""
        self.version += 1
        self.updated_at = _now_iso()

    def _rebuild_caches(self):
        """重建内部索引缓存"""
        self._nodes_by_id: dict[str, WorkflowNode] = {n.id: n for n in self.nodes}
        self._gateways_by_id: dict[str, WorkflowGateway] = {g.id: g for g in self.gateways}

    def get_node(self, node_id: str) -> WorkflowNode | None:
        if not hasattr(self, '_nodes_by_id'):
            self._rebuild_caches()
        return self._nodes_by_id.get(node_id)

    def get_gateway(self, gateway_id: str) -> WorkflowGateway | None:
        if not hasattr(self, '_gateways_by_id'):
            self._rebuild_caches()
        return self._gateways_by_id.get(gateway_id)

    def get_next_node_id(self, current_node_id: str) -> str | None:
        """按 edges 获取当前节点的下一个节点 ID（串行模式）。"""
        for e in self.edges:
            if e.source == current_node_id:
                return e.target
        return None

    def auto_pair_gateways(self) -> list[str]:
        """自动为每个 ParallelGateway 推导配对的 ConvergeGateway。

        从并行网关的每条出边出发做 BFS，找到所有出边路径共同到达的
        第一个多入边单出边的汇聚网关，填入 converge_gateway_id。

        Returns:
            错误信息列表，为空表示成功
        """
        errors: list[str] = []
        if not self.gateways:
            return errors

        # 构建邻接表（包含网关和普通节点）
        adj: dict[str, list[str]] = {}
        for e in self.edges:
            adj.setdefault(e.source, []).append(e.target)

        parallel_gws = [g for g in self.gateways if g.gateway_type == "parallel"]
        converge_gws = {g.id: g for g in self.gateways if g.gateway_type == "converge"}

        for pg in parallel_gws:
            out_targets = adj.get(pg.id, [])
            if len(out_targets) < 2:
                continue

            # 收集每条出边分支能达到的所有节点
            # 注意：每个分支的可达集必须包含并行网关自身，
            # 以处理汇聚网关与并行网关直接相连的拓扑。
            branch_reachable: list[set[str]] = []
            for target in out_targets:
                reachable: set[str] = {pg.id}
                stack = [target]
                visited: set[str] = set()
                while stack:
                    cur = stack.pop()
                    if cur in visited:
                        continue
                    visited.add(cur)
                    reachable.add(cur)
                    for next_id in adj.get(cur, []):
                        stack.append(next_id)
                branch_reachable.append(reachable)

            # 找到所有分支都能到达的汇聚网关
            pg.converge_gateway_id = None
            for cid, cg in converge_gws.items():
                if cid == pg.id:
                    continue
                if all(cid in reachable for reachable in branch_reachable):
                    pg.converge_gateway_id = cid
                    break

            if pg.converge_gateway_id is None:
                errors.append(f"并行网关 {pg.label or pg.id} 缺少对应的汇聚网关")

        return errors




