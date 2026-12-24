"""WorkflowDef 的执行计划、变量引用与定义校验。"""

from __future__ import annotations

from typing import Any

from .failure_policy import (
    MAX_AUTO_RETRY_COUNT,
    MAX_AUTO_RETRY_INTERVAL_SECONDS,
)
from .output_validation import (
    MAX_JSON_FIELD_MIN_CHARS,
    is_valid_json_field_path,
)
from .variable_resolution import _PLACEHOLDER_RE


def _is_integer_in_range(value: Any, *, minimum: int, maximum: int) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and minimum <= value <= maximum
    )


class WorkflowDefPlanMixin:
    def get_execution_plan(
        self,
        *,
        start_node_id: str | None = None,
        stop_before_node_id: str | None = None,
    ) -> list[dict]:
        """生成带并行/条件标记的执行计划。

        对于无网关的简单工作流，返回纯串行计划（向后兼容）。
        对于有网关的工作流，返回混合调度计划。

        新增 condition_gateway 步骤，并自动检测回环（循环结构）。
        start_node_id 与 stop_before_node_id 用于生成条件分支的结构化子计划；
        子计划仍保留其中的并行和其他控制流步骤。
        """
        if not self.edges:
            return [
                {"type": "node", "node_id": n.id}
                for n in self.nodes
                if not (n.id.startswith("__") and n.id.endswith("__"))
                and (start_node_id is None or n.id == start_node_id)
                and n.id != stop_before_node_id
            ]

        # 构建邻接表
        adj: dict[str, list[str]] = {}
        for e in self.edges:
            adj.setdefault(e.source, []).append(e.target)

        # 找到起点。条件分支可显式指定入口，并在公共汇合点前停止。
        if start_node_id:
            start_id = start_node_id
        else:
            all_sources = set(adj.keys())
            all_targets = {t for targets in adj.values() for t in targets}
            start_candidates = all_sources - all_targets
            start_id = next(iter(start_candidates)) if start_candidates else "__start__"
        if (
            start_node_id is None
            and start_id == "__start__"
            and "__start__" not in adj
        ):
            return [{"type": "node", "node_id": n.id} for n in self.nodes if not (n.id.startswith("__") and n.id.endswith("__"))]

        # 如果没有网关，回退到串行
        if not self.gateways:
            plan: list[dict] = []
            visited: set[str] = set()
            current = start_id
            while (
                current
                and current not in visited
                and current != stop_before_node_id
            ):
                visited.add(current)
                node_def = self.get_node(current)
                if node_def:
                    plan.append({"type": "node", "node_id": current})
                next_nodes = adj.get(current, [])
                current = next_nodes[0] if next_nodes else None
            return plan

        # 有网关：遍历生成混合计划
        parallel_gw_map = {g.id: g for g in self.gateways if g.gateway_type == "parallel"}
        converge_gw_map = {g.id: g for g in self.gateways if g.gateway_type == "converge"}
        condition_gw_map = {g.id: g for g in self.gateways if g.gateway_type == "condition"}
        loop_gw_map = {g.id: g for g in self.gateways if g.gateway_type == "loop"}

        plan: list[dict] = []
        visited: set[str] = set()
        visited_order: list[str] = []  # 维护访问顺序（用于回环检测）
        current = start_id

        while (
            current
            and current not in visited
            and current != stop_before_node_id
        ):
            visited.add(current)
            visited_order.append(current)

            if current in parallel_gw_map:
                pg = parallel_gw_map[current]
                cid = pg.converge_gateway_id
                plan.append({
                    "type": "parallel_gateway",
                    "gateway_id": current,
                    "converge_gateway_id": cid or "",
                })

                out_targets = adj.get(current, [])
                for bi, target in enumerate(out_targets):
                    branch_nodes: list[str] = []
                    bc = target
                    branch_visited: set[str] = set()
                    while bc and bc not in branch_visited and bc != cid:
                        branch_visited.add(bc)
                        if bc in converge_gw_map:
                            break
                        node_def = self.get_node(bc)
                        if node_def:
                            branch_nodes.append(bc)
                        next_nodes = adj.get(bc, [])
                        bc = next_nodes[0] if next_nodes else None
                    plan.append({
                        "type": "branch",
                        "nodes": branch_nodes,
                        "branch_index": bi,
                    })
                    for bn in branch_nodes:
                        visited.add(bn)

                if cid:
                    plan.append({
                        "type": "converge_gateway",
                        "gateway_id": cid,
                        "parallel_gateway_id": current,
                    })
                    visited.add(cid)
                    visited_order.append(cid)
                    next_after = adj.get(cid, [])
                    current = next_after[0] if next_after else None
                else:
                    current = None

            elif current in condition_gw_map:
                # 条件网关：检查是否存在回环
                out_targets = adj.get(current, [])
                branches: list[dict] = []
                loop_detected = False
                loop_body_nodes: list[str] = []
                loop_continue_branch: dict | None = None
                loop_exit_branch: dict | None = None

                for target in out_targets:
                    edge = next((e for e in self.edges if e.source == current and e.target == target), None)
                    branch_info = {
                        "target": target,
                        "condition": edge.condition if edge and edge.condition else None,
                    }
                    branches.append(branch_info)

                    # 检测回环：出边指向已访问过的节点
                    if target in visited and target != current:
                        loop_detected = True
                        loop_continue_branch = branch_info
                        # loop_body: 从 target 到 current 这段的节点（不含 current 即条件网关本身）
                        try:
                            start_idx = visited_order.index(target)
                            end_idx = visited_order.index(current)
                            gateway_ids = {g.id for g in self.gateways}
                            loop_body_nodes = [
                                nid for nid in visited_order[start_idx:end_idx]
                                if self.get_node(nid) and nid not in gateway_ids
                            ]
                        except ValueError:
                            loop_body_nodes = []

                # 找到退出分支（非回环的出边）
                if loop_detected:
                    for bi in branches:
                        if bi["target"] != (loop_continue_branch["target"] if loop_continue_branch else ""):
                            loop_exit_branch = bi
                            break

                step: dict = {
                    "type": "condition_gateway",
                    "gateway_id": current,
                    "branches": branches,
                }
                if loop_detected and loop_body_nodes:
                    step["loop"] = True
                    step["loop_body_nodes"] = loop_body_nodes
                    step["continue_branch"] = loop_continue_branch
                    step["exit_branch"] = loop_exit_branch
                plan.append(step)

                # 没检测到循环时，计算汇合点（供引擎跳过非选中分支使用）
                if not loop_detected:
                    branch_targets = [bi["target"] for bi in branches]
                    convergence = self._find_convergence_node(self.edges, branch_targets)
                    step["convergence_node_id"] = convergence or ""
                    # 仍沿第一条分支继续构建 plan，非选中分支的节点通过 skipped 标记跳过
                    current = out_targets[0] if out_targets else None
                else:
                    # 循环场景：引擎自行处理调度，这里标记循环结束后的出口
                    current = loop_exit_branch["target"] if loop_exit_branch else None

            elif current in loop_gw_map:
                # 循环网关：出边正好 2 条，is_default=true 是 exit，另一条是 continue
                lg = loop_gw_map[current]
                out_targets = adj.get(current, [])
                continue_target: str | None = None
                exit_target: str | None = None

                for target in out_targets:
                    edge = next((e for e in self.edges if e.source == current and e.target == target), None)
                    is_default = edge.condition and edge.condition.get("is_default") if edge else False
                    if is_default:
                        exit_target = target
                    else:
                        continue_target = target

                if not continue_target:
                    continue_target = out_targets[0] if out_targets else None

                # 计算 loop body：从 continue_target 出发 BFS，直到遇到当前 loop 网关自身（形成回环）
                gateway_ids_set = {g.id for g in self.gateways}
                loop_body: list[str] = []
                if continue_target:
                    body_visited: set[str] = set()
                    stack = [continue_target]
                    while stack:
                        nid = stack.pop()
                        if nid == current or nid in body_visited:
                            continue
                        body_visited.add(nid)
                        node_def = self.get_node(nid)
                        if node_def and nid not in gateway_ids_set:
                            loop_body.append(nid)
                        for next_id in adj.get(nid, []):
                            if next_id != current:
                                stack.append(next_id)

                plan.append({
                    "type": "loop_gateway",
                    "gateway_id": current,
                    "loop_body_nodes": loop_body,
                    "continue_target": continue_target,
                    "exit_target": exit_target,
                })

                # 拓扑上，循环结束后的入口是 exit 边
                current = exit_target

            elif current in converge_gw_map:
                next_nodes = adj.get(current, [])
                current = next_nodes[0] if next_nodes else None
            else:
                node_def = self.get_node(current)
                if node_def:
                    plan.append({"type": "node", "node_id": current})
                next_nodes = adj.get(current, [])
                current = next_nodes[0] if next_nodes else None

        return plan

    def get_variable_references(self) -> dict[str, list[str]]:
        """计算变量→节点引用映射。

        扫描所有节点的文本字段（label, agent_type, system_prompt_template,
        first_message, node_params）和 var_bindings，构建 {variable_key: [node_id, ...]} 映射。
        node_params 递归扫描字符串值，确保脚本 argv 等嵌套参数引用被正确检测。
        """
        def iter_text_values(value: Any):
            if isinstance(value, str):
                yield value
            elif isinstance(value, dict):
                for nested_value in value.values():
                    yield from iter_text_values(nested_value)
            elif isinstance(value, (list, tuple)):
                for nested_value in value:
                    yield from iter_text_values(nested_value)

        refs: dict[str, set[str]] = {}
        for node in self.nodes:
            texts = [node.label, node.agent_type,
                     node.system_prompt_template, node.first_message,
                     node.output_file_path, node.model_override]
            for text in texts:
                if not text:
                    continue
                for match in _PLACEHOLDER_RE.finditer(text):
                    key = match.group(1)
                    refs.setdefault(key, set()).add(node.id)
            # 扫描 node_params 中的字符串值（包括 script_argv 等嵌套参数）
            for param_value in (node.node_params or {}).values():
                for text in iter_text_values(param_value):
                    if not text:
                        continue
                    for match in _PLACEHOLDER_RE.finditer(text):
                        key = match.group(1)
                        refs.setdefault(key, set()).add(node.id)
            for binding in (node.var_bindings or {}).values():
                if isinstance(binding, dict) and binding.get("var_key"):
                    key = binding["var_key"]
                    refs.setdefault(key, set()).add(node.id)
        return {k: sorted(v) for k, v in refs.items()}

    def validate(self) -> list[str]:
        """校验工作流定义的完整性。返回错误信息列表，为空表示校验通过。

        校验规则：
        1. 如果没有任何节点，视为空工作流，允许保存
        2. 如果有节点，必须存在从 START 到 END 的完整连线
        3. 所有节点都必须在连线上（无孤立节点）
        4. 并行网关至少 2 条出边，汇聚网关至少 2 条入边、仅 1 条出边
        5. 并行网关出边不能直接连汇聚网关
        6. 每个并行网关必须有配对的汇聚网关
        7. 禁止嵌套并行
        8. 条件网关至少 2 条出边、1 条入边，必须有一条默认分支
        """
        errors: list[str] = []
        if self.http_execution_policy not in {"public", "internal_only"}:
            errors.append(
                "http_execution_policy 必须是 public 或 internal_only"
            )
        agent_nodes = [n for n in self.nodes if not (n.id.startswith("__") and n.id.endswith("__"))]

        for node_def in agent_nodes:
            node_label = node_def.label or node_def.id
            if type(node_def.output_repair_max_count) is not int or node_def.output_repair_max_count < 0:
                errors.append(
                    f"节点 '{node_label}' 的原会话修正次数必须是非负整数"
                )
            if type(node_def.disable_compression) is not bool:
                errors.append(
                    f"节点 '{node_label}' 的不启用压缩必须是布尔值"
                )
            if not _is_integer_in_range(
                node_def.auto_retry_count,
                minimum=0,
                maximum=MAX_AUTO_RETRY_COUNT,
            ):
                errors.append(
                    f"节点 '{node_label}' 的自动重试次数必须是 "
                    f"0 到 {MAX_AUTO_RETRY_COUNT} 的整数"
                )
            if not _is_integer_in_range(
                node_def.auto_retry_interval_seconds,
                minimum=0,
                maximum=MAX_AUTO_RETRY_INTERVAL_SECONDS,
            ):
                errors.append(
                    f"节点 '{node_label}' 的自动重试间隔必须是 "
                    f"0 到 {MAX_AUTO_RETRY_INTERVAL_SECONDS} 秒的整数"
                )
            if node_def.node_type != "agent" and (
                node_def.require_non_empty_output
                or node_def.json_output_field
                or node_def.json_output_field_min_chars
            ):
                errors.append(
                    f"节点 '{node_label}' 不是 Agent 节点，不能配置 LLM 输出校验"
                )
                continue
            if not isinstance(node_def.require_non_empty_output, bool):
                errors.append(
                    f"节点 '{node_label}' 的 LLM 非空输出校验必须是布尔值"
                )
            has_json_field = bool(
                isinstance(node_def.json_output_field, str)
                and node_def.json_output_field.strip()
            )
            has_json_minimum = node_def.json_output_field_min_chars != 0
            if has_json_field != has_json_minimum:
                errors.append(
                    f"节点 '{node_label}' 的 JSON 字段路径和最小字数必须同时配置"
                )
            if has_json_field and not is_valid_json_field_path(
                node_def.json_output_field
            ):
                errors.append(
                    f"节点 '{node_label}' 的 JSON 字段路径格式无效"
                )
            if has_json_minimum and not _is_integer_in_range(
                node_def.json_output_field_min_chars,
                minimum=1,
                maximum=MAX_JSON_FIELD_MIN_CHARS,
            ):
                errors.append(
                    f"节点 '{node_label}' 的 JSON 字段最小字数必须是 "
                    f"1 到 {MAX_JSON_FIELD_MIN_CHARS} 的整数"
                )

        # 空工作流允许保存
        if not agent_nodes:
            return errors

        # 子流程节点必须指定目标流程（在连线校验前执行）
        for node_def in self.nodes:
            if node_def.node_type == "subprocess" and not node_def.sub_workflow_id:
                errors.append(f"子流程节点 '{node_def.label or node_def.id}' 未指定目标流程，请打开节点配置选择要嵌套的流程模板")
        if errors:
            return errors

        if not self.edges:
            errors.append("工作流中存在节点，但没有任何连线")
            return errors

        # 收集上下游关系
        sources = {e.source for e in self.edges}
        targets = {e.target for e in self.edges}
        all_in_edges = sources | targets
        agent_ids = {n.id for n in agent_nodes}

        # 构建邻接表
        adj: dict[str, list[str]] = {}
        rev_adj: dict[str, list[str]] = {}  # 反向邻接
        for e in self.edges:
            adj.setdefault(e.source, []).append(e.target)
            rev_adj.setdefault(e.target, []).append(e.source)

        # --- 网关校验 ---
        parallel_gws = [g for g in self.gateways if g.gateway_type == "parallel"]
        converge_gws = [g for g in self.gateways if g.gateway_type == "converge"]

        # 并行网关：至少 2 条出边
        for pg in parallel_gws:
            out_count = len(adj.get(pg.id, []))
            if out_count < 2:
                errors.append(f"并行网关 {pg.label or pg.id} 出边少于 2 条，无法创建并行分支")
            else:
                # 出边不能直接连汇聚网关
                for target in adj.get(pg.id, []):
                    if target in {c.id for c in converge_gws}:
                        errors.append(f"并行网关 {pg.label or pg.id} 的出边直接连到了汇聚网关，两者之间必须有至少一个可执行节点")

        # 汇聚网关：至少 2 条入边，恰好 1 条出边
        for cg in converge_gws:
            in_count = len(rev_adj.get(cg.id, []))
            out_count = len(adj.get(cg.id, []))
            if in_count < 2:
                errors.append(f"汇聚网关 {cg.label or cg.id} 入边少于 2 条")
            if out_count != 1:
                errors.append(f"汇聚网关 {cg.label or cg.id} 出边必须恰好 1 条，当前为 {out_count}")

        # 嵌套并行检查：在一个并行网关→汇聚网关区块内，不能再有并行网关
        if parallel_gws and converge_gws:
            converge_ids = {c.id for c in converge_gws}
            for pg in parallel_gws:
                cid = pg.converge_gateway_id
                if not cid:
                    continue
                # 遍历每条出边分支中的节点
                for target in adj.get(pg.id, []):
                    stack = [target]
                    branch_visited: set[str] = set()
                    while stack:
                        cur = stack.pop()
                        if cur in branch_visited or cur == cid or cur in converge_ids:
                            continue
                        branch_visited.add(cur)
                        if cur in {p.id for p in parallel_gws}:
                            errors.append(f"并行网关 {pg.label or pg.id} 的分支内嵌套了另一个并行网关，当前不支持嵌套并行")
                            break
                        for next_id in adj.get(cur, []):
                            stack.append(next_id)

        # --- 条件网关校验 ---
        condition_gws = [g for g in self.gateways if g.gateway_type == "condition"]
        for cg in condition_gws:
            out_edges = [e for e in self.edges if e.source == cg.id]
            in_count = len(rev_adj.get(cg.id, []))
            if in_count < 1:
                errors.append(f"条件网关 {cg.label or cg.id} 入边少于 1 条")
            out_count = len(adj.get(cg.id, []))
            if out_count < 2:
                errors.append(f"条件网关 {cg.label or cg.id} 出边少于 2 条（需要至少一个条件分支 + 一个默认分支）")
            has_default = any(e.condition and e.condition.get("is_default") for e in out_edges)
            if not has_default:
                errors.append(f"条件网关 {cg.label or cg.id} 缺少默认分支（必须有一条出边设为默认）")
            # 检查条件表达式基本格式
            for e in out_edges:
                if e.condition and not e.condition.get("is_default"):
                    expr = e.condition.get("expression", "")
                    if not expr.strip():
                        errors.append(f"条件网关 {cg.label or cg.id} 的分支 '{e.condition.get('label', '')}' 表达式为空")

        # --- 循环网关校验 ---
        loop_gws = [g for g in self.gateways if g.gateway_type == "loop"]
        for lg in loop_gws:
            out_edges = [e for e in self.edges if e.source == lg.id]
            in_count = len(rev_adj.get(lg.id, []))
            if in_count < 1:
                errors.append(f"循环网关 {lg.label or lg.id} 入边少于 1 条")
            out_count = len(adj.get(lg.id, []))
            if out_count != 2:
                errors.append(f"循环网关 {lg.label or lg.id} 出边必须恰好 2 条（一条循环体，一条退出），当前为 {out_count}")
            has_default = any(e.condition and e.condition.get("is_default") for e in out_edges)
            if not has_default:
                errors.append(f"循环网关 {lg.label or lg.id} 缺少退出分支（必须有一条出边设为默认）")
            # 禁止嵌套循环
            all_loop_ids = {g.id for g in loop_gws}
            loop_body_set = self._compute_loop_body_node_ids(lg.id, adj)
            for body_nid in loop_body_set:
                if body_nid in all_loop_ids:
                    errors.append(f"循环网关 {lg.label or lg.id} 的循环体内包含另一个循环网关 {body_nid}，不支持嵌套循环")

        # --- 网关 ID 不能与节点 ID 重叠 ---
        gateway_ids = {g.id for g in self.gateways}
        overlap = agent_ids & gateway_ids
        if overlap:
            errors.append(f"网关 ID 与节点 ID 冲突: {', '.join(sorted(overlap))}，网关不能同时存在于 nodes 和 gateways 数组中")

        # --- 普通节点多出边检测（无网关时并行结构无效） ---
        gateway_ids_set = {g.id for g in self.gateways}
        for node_id in agent_ids:
            # 跳过网关节点
            if node_id in gateway_ids_set:
                continue
            out_targets = adj.get(node_id, [])
            if len(out_targets) > 1:
                node_def = self.get_node(node_id)
                node_label = node_def.label if node_def else node_id
                errors.append(
                    f"节点 {node_label} 有 {len(out_targets)} 条出边，但未使用并行网关。"
                    f"请从左侧「流程控制」拖入并行网关和汇聚网关来创建并行结构"
                )

        # --- 原有点边校验 ---
        # 检查孤立节点：每个 agent 节点必须在 edges 或 gateways 中出现
        edge_node_ids = all_in_edges | gateway_ids
        orphaned = agent_ids - edge_node_ids
        if orphaned:
            errors.append(f"存在未连线的节点: {', '.join(sorted(orphaned))}")

        # 检查 START 是否连接了后续节点
        start_has_out = any(e.source == "__start__" for e in self.edges)
        if not start_has_out:
            errors.append("START 节点未连接到任何 Agent 节点")

        # 检查是否有节点连接到 END
        end_has_in = any(e.target == "__end__" for e in self.edges)
        if not end_has_in:
            errors.append("没有节点连接到 END 节点")

        # 检查从 __start__ 到 __end__ 的完整路径
        if start_has_out and end_has_in:
            visited_start: set[str] = set()
            stack = ["__start__"]
            while stack:
                cur = stack.pop()
                if cur in visited_start:
                    continue
                visited_start.add(cur)
                for next_id in adj.get(cur, []):
                    stack.append(next_id)
            if "__end__" not in visited_start:
                errors.append("从 START 到 END 的连接不完整（存在断链）")

            # 反向检查：出现在连线中的每个 agent 节点应该都能从 START 到达
            for nid in agent_ids & edge_node_ids:
                if nid not in visited_start:
                    errors.append(f"节点 {nid} 不在从 START 出发的路径上")

        return errors

    def _compute_loop_body_node_ids(self, gateway_id: str,
                                     adj: dict[str, list[str]]) -> set[str]:
        """计算循环网关的循环体内所有非网关节点 ID 集合（供 validate 和 engine 使用）。"""
        out_targets = adj.get(gateway_id, [])
        continue_target: str | None = None
        for target in out_targets:
            edge = next((e for e in self.edges if e.source == gateway_id and e.target == target), None)
            is_default = edge.condition and edge.condition.get("is_default") if edge else False
            if not is_default:
                continue_target = target
                break
        if not continue_target:
            return set()

        gateway_ids_set = {g.id for g in self.gateways}
        body_set: set[str] = set()
        stack = [continue_target]
        visited: set[str] = set()
        while stack:
            nid = stack.pop()
            if nid == gateway_id or nid in visited:
                continue
            visited.add(nid)
            node_def = self.get_node(nid)
            if node_def and nid not in gateway_ids_set:
                body_set.add(nid)
            for next_id in adj.get(nid, []):
                if next_id != gateway_id:
                    stack.append(next_id)
        return body_set
