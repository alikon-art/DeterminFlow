"""Workflow JSON 安全修复必须保留模型已生成的数据。"""

from __future__ import annotations

import asyncio
import json

from src.workflow.output_repair import prepare_json_file_output


def test_safe_json_repair_preserves_commas_inside_generated_string_values():
    """路径：Agent JSON 文件输出仅有末尾逗号，触发本地 safe_repair。

    后果：正文里的 ,} 和 ,] 被当作结构逗号删除，校验成功却写入被改写的正文。
    产品位置：src/workflow/json_output.py::_remove_trailing_commas，
    经 src/workflow/output_repair.py::prepare_json_file_output 调用。
    不变量：修复 JSON 结构不得改动字符串值中的任何字符。
    """
    body = "门上的暗号是 ,} 和 ,]，必须逐字保留。"
    raw_output = json.dumps({"body": body}, ensure_ascii=False)[:-1] + ",}"

    result = asyncio.run(prepare_json_file_output(
        raw_output=raw_output,
        node_params={"json_repair_policy": "safe_repair"},
        output_file_path="chapters/chapter.json",
    ))

    assert result["success"] is True
    assert json.loads(result["text"]) == {"body": body}, (
        "安全修复应只删除字符串之外的末尾逗号，必须原样保留已生成的正文"
    )


def test_fenced_valid_json_with_chinese_dialogue_is_accepted_without_mutation():
    """路径：模型用 Markdown 围栏包裹合法 JSON，正文包含普通中文对话引号。

    后果：去除围栏后继续全局替换中文引号，破坏字符串边界，合格章节被判失败。
    产品位置：src/workflow/json_output.py::safe_repair_json_text、_normalize_quotes。
    不变量：无歧义地去掉围栏后已合法的 JSON 必须接受并保留正文。
    """
    body = "“你回来了。”她说，“我一直在等你。”"
    raw_output = "```json\n" + json.dumps({"body": body}, ensure_ascii=False) + "\n```"

    result = asyncio.run(prepare_json_file_output(
        raw_output=raw_output,
        node_params={},
        output_file_path="chapters/chapter.json",
    ))

    assert result["success"] is True, (
        "合法 JSON 仅被 Markdown 围栏包裹时，应保留中文对话引号并成功提取；"
        f"实际结果：{result}"
    )
    assert json.loads(result["text"]) == {"body": body}
