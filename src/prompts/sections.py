"""
PromptSection 数据模型与工厂函数
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.core.token_count import count_text


@dataclass
class PromptSection:
    """
    单个提示词段落的数据模型。

    Attributes:
        name: section 标识符
        content: section 内容
        cache_break: 是否需要每轮重新计算
        cache_break_reason: 为什么此 section 需要每次重建
    """
    name: str
    content: str
    cache_break: bool = False
    cache_break_reason: str = ""


def static_section(name: str, content: str) -> PromptSection:
    """创建静态（可缓存）section。"""
    return PromptSection(name=name, content=content, cache_break=False)


def DANGEROUS_uncached_section(
    name: str,
    content: str,
    reason: str,
) -> PromptSection:
    """
    创建非缓存 section。

    警告：此类 section 每次 LLM 调用都会重新计算，会破坏 prompt cache。
    强制提供 reason 参数作为心理障碍机制。
    """
    if not reason:
        raise ValueError(
            f"DANGEROUS_uncached_section '{name}' 必须提供 reason 参数。"
            "如果此 section 实际上是静态的，请使用 static_section() 代替。"
        )
    return PromptSection(
        name=name,
        content=content,
        cache_break=True,
        cache_break_reason=reason,
    )


class SectionOrderError(ValueError):
    """共享 sections 在写入前拒绝非整数 order。"""


def _is_directly_sortable_order(order: object) -> bool:
    """bool、int、float 可以和现有整数 order 一起比较。None、字符串和容器不行。"""
    if isinstance(order, bool):
        return True
    if isinstance(order, int):
        return True
    return isinstance(order, float)


def section_sort_order(section: object, default: int = 0) -> int | float | bool:
    """沿用 sorted 键的缺省值。缺失、None 和其他不能比较的值使用 default。"""
    if not isinstance(section, dict) or "order" not in section:
        return default
    order = section["order"]
    if _is_directly_sortable_order(order):
        return order
    return default


def displayed_section_order(section: object, index: int) -> int | float | bool:
    """缺键时仍用枚举下标。已存在但无法比较的 order 用排序缺省值 0，不把 None 交出去。"""
    if not isinstance(section, dict) or "order" not in section:
        return index
    order = section["order"]
    if _is_directly_sortable_order(order):
        return order
    return 0


def section_for_read(section: dict) -> dict:
    """返回给后续 sorted 使用的 section。

    只复制无法比较的那一项，并把 order 改成排序缺省值 0。
    不修改调用方传入的 dict，也不写回配置文件。
    """
    if not isinstance(section, dict) or "order" not in section:
        return section
    if _is_directly_sortable_order(section["order"]):
        return section
    return {**section, "order": 0}


def reject_non_integer_order(order: object) -> int:
    """合法整数保持原值。bool 不是这里的合法整数。"""
    if isinstance(order, bool) or not isinstance(order, int):
        raise SectionOrderError("order 必须是整数")
    return order


def resolve_stored_order(order: object, *, if_empty: int) -> int:
    """None 使用该写入点原来的缺省整数。其他非整数拒绝写入。"""
    if order is None:
        return if_empty
    return reject_non_integer_order(order)


def prepare_sections_for_storage(sections: object) -> list[dict[str, Any]]:
    """整包检查 order。任一 section 非法时抛出，调用方不得写共享配置。"""
    if not isinstance(sections, list):
        raise SectionOrderError("sections 必须是列表")
    prepared: list[dict[str, Any]] = []
    for section in sections:
        if not isinstance(section, dict):
            raise SectionOrderError("每个 section 必须是对象")
        item = dict(section)
        item.pop("token_estimate", None)
        item.pop("content_preview", None)
        if "order" in item:
            item["order"] = resolve_stored_order(item["order"], if_empty=0)
        prepared.append(item)
    return prepared


def dump_sections(config_sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """导出 sections 详情列表，供前端编排页管理。

    通用实现，可被 sub_agent_prompts / compressor_prompts 等模块复用。
    """
    sections = sorted(config_sections, key=lambda sec: section_sort_order(sec, 0))
    return [
        {
            "name": sec.get("name", ""),
            "content": sec.get("content", ""),
            "token_estimate": count_text(sec.get("content", "")),
            "cache_break": sec.get("cache_break", False),
            "cache_break_reason": sec.get("cache_break_reason", ""),
            "enabled": sec.get("enabled", True),
            "workflow_only": sec.get("workflow_only", False),
            "chat_only": sec.get("chat_only", False),
            "order": displayed_section_order(sec, i),
        }
        for i, sec in enumerate(sections)
    ]
