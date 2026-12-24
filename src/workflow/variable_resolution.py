from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import aiofiles


_PLACEHOLDER_RE = re.compile(r"\{\{([\w.-]+)\}\}")
_NESTED_LIST_RE = re.compile(r"\{\{(\w+)\[(\w+)\]\}\}")
_NESTED_DICT_RE = re.compile(r"\{\{(\w+)\.(\w+)\}\}")
_LOOP_EXPR_RE = re.compile(
    r"^for\s+(\w+(?:\s*,\s*\w+)?)\s+in\s+"
    r"(?:range\((\d+)(?:\s*,\s*(\d+))?\)|(\w+))\s*$"
)
_MAX_RESOLVE_DEPTH = 10

logger = logging.getLogger(__name__)


def _try_parse_json(value: str) -> tuple[bool, object]:
    """尝试将字符串解析为 JSON（list/dict），返回解析状态和值。"""
    stripped = value.strip()
    if not stripped:
        return False, value
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, (list, dict)):
            return True, parsed
    except (json.JSONDecodeError, ValueError):
        pass
    return False, value


def _placeholder_text(value: object) -> str:
    """Convert JSON-compatible Workflow values to deterministic text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, bool, int, float)):
        return json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    return str(value)


def parse_loop_expression(expression: str) -> dict:
    """解析循环网关出边表达式，返回迭代元信息。"""
    expr = expression.strip()
    match = _LOOP_EXPR_RE.match(expr)
    if not match:
        raise ValueError(
            f"循环表达式格式错误: '{expr}'。"
            "支持: for item in list_var / for key, value in dict_var / "
            "for i in range(N[,M])"
        )

    var_part = match.group(1).strip()
    range_start_str = match.group(2)
    range_end_str = match.group(3)
    identifier = match.group(4)

    if range_start_str is not None:
        start = int(range_start_str)
        end = int(range_end_str) if range_end_str else start
        if not range_end_str:
            start = 0
        return {
            "mode": "range",
            "iter_var": var_part,
            "range_start": start,
            "range_end": end,
        }
    if identifier:
        if "," in var_part:
            vars_ = [value.strip() for value in var_part.split(",", 1)]
            if len(vars_) != 2:
                raise ValueError("dict 遍历需要恰好两个变量: for key, value in ...")
            return {
                "mode": "dict",
                "iter_var": (vars_[0], vars_[1]),
                "source": identifier,
            }
        return {
            "mode": "list",
            "iter_var": var_part,
            "source": identifier,
        }
    raise ValueError(f"无法解析循环表达式: {expr}")


# (text, literal)。literal 为 True 时，这段文字来自已读取的文件正文。
_Span = tuple[str, bool]


def _merge_spans(spans: list[_Span]) -> list[_Span]:
    """合并相邻且来源相同的片段。文件片段不会和模板片段并成一段。"""
    merged: list[_Span] = []
    for text, literal in spans:
        if not text:
            continue
        if merged and merged[-1][1] == literal:
            merged[-1] = (merged[-1][0] + text, literal)
            continue
        merged.append((text, literal))
    return merged


def _render_spans(spans: list[_Span]) -> str:
    return "".join(text for text, _literal in spans)


def _expand_template(
    value: str,
    values: dict[str, str],
    file_texts: dict[str, str] | None,
    visited: set[str] | None = None,
    depth: int = 0,
) -> list[_Span]:
    """展开一层模板中的 {{key}}，并保留文件正文的来源。

    未知占位符保留原文，并继续处理同一模板里后面的占位符。
    file_texts 里的 key 插入文件正文，调用方不能再把这段正文当成模板。
    """
    if not value or "{{" not in value:
        return [(value or "", False)]
    if visited is None:
        visited = set()
    if depth > _MAX_RESOLVE_DEPTH:
        raise ValueError(
            f"变量展开超过最大深度 {_MAX_RESOLVE_DEPTH}，可能存在深层嵌套引用"
        )

    pieces: list[_Span] = []
    cursor = 0
    for match in _PLACEHOLDER_RE.finditer(value):
        key = match.group(1)
        pieces.append((value[cursor:match.start()], False))
        cursor = match.end()
        if file_texts is not None and key in file_texts:
            pieces.append((file_texts[key], True))
            continue
        if key not in values:
            pieces.append((match.group(0), False))
            continue
        if key in visited:
            raise ValueError(f"变量循环引用: {' -> '.join(visited)} -> {key}")
        pieces.extend(
            _expand_template(
                values[key] or "",
                values,
                file_texts,
                visited | {key},
                depth + 1,
            )
        )
    pieces.append((value[cursor:], False))
    return _merge_spans(pieces)


def _resolve_nested_value(
    value: str,
    values: dict[str, str],
    visited: set[str] | None = None,
    depth: int = 0,
) -> str:
    """展开路径和普通声明里的 {{key}}。这里不读取 file 正文。"""
    return _render_spans(_expand_template(value, values, None, visited, depth))


def _variable_attribute(variable, name: str, default):
    if hasattr(variable, name):
        return getattr(variable, name)
    return variable.get(name, default)


def _file_requirements(variables: list | None) -> dict[str, object]:
    """返回 file 变量的 required 标志，后出现的同名定义覆盖前面的定义。"""
    requirements: dict[str, object] = {}
    for variable in variables or []:
        if _variable_attribute(variable, "type", "text") != "file":
            continue
        key = _variable_attribute(variable, "key", "")
        if key:
            requirements[key] = _variable_attribute(variable, "required", False)
    return requirements


def resolve_workspace_file_path(shared_ws: str | Path, target: str) -> Path:
    """Resolve a workflow file path and fail closed outside its workspace."""
    if not shared_ws:
        raise ValueError("未配置 Workflow workspace，拒绝访问文件")
    workspace = Path(shared_ws).resolve()
    requested = Path(target)
    resolved = (
        requested.resolve()
        if requested.is_absolute()
        else (workspace / requested).resolve()
    )
    if not resolved.is_relative_to(workspace):
        raise ValueError(f"Workflow 文件路径越出 workspace: {target}")
    return resolved


async def _read_file_variable(
    key: str,
    path_value: str,
    required: object,
    shared_ws: str,
) -> str:
    """按已解析路径读取 file 变量。

    缺失或读失败时，必填变量抛出异常，可选变量返回空字符串。
    """
    file_path_str = path_value.strip()
    if not file_path_str:
        return ""
    file_path = resolve_workspace_file_path(shared_ws, file_path_str)
    try:
        if file_path.exists() and file_path.is_file():
            async with aiofiles.open(file_path, "r", encoding="utf-8") as file:
                content = await file.read()
            logger.info(f"文件变量 {key} 已读取: {file_path}")
            return content
        if required:
            raise FileNotFoundError(
                f"文件变量 {key} 必填但文件不存在: {file_path}"
            )
        logger.warning(f"文件变量 {key} 文件不存在，替换为空: {file_path}")
        return ""
    except FileNotFoundError:
        raise
    except Exception as exc:
        logger.error(f"读取文件变量 {key} 失败 ({file_path}): {exc}")
        if required:
            raise
        return ""


def _resolved_declared_values(string_values: dict[str, str]) -> dict[str, str]:
    """用变量原始声明展开路径和普通嵌套。

    展开失败时保留该变量的原始声明。
    """
    resolved: dict[str, str] = {}
    for key, original in string_values.items():
        try:
            resolved[key] = _resolve_nested_value(original, string_values)
        except ValueError as exc:
            logger.warning(f"变量 {key} 嵌套展开失败: {exc}")
            resolved[key] = original
    return resolved


def _spans_from_text(text: str, literal: bool) -> list[_Span]:
    if not text:
        return []
    return [(text, literal)]


def _content_spans(
    string_values: dict[str, str],
    path_resolved: dict[str, str],
    file_texts: dict[str, str],
) -> dict[str, list[_Span]]:
    """得到带出来源的变量文本。没有 file 正文时，结果与路径展开一致。"""
    if not file_texts:
        return {
            key: _spans_from_text(value, False)
            for key, value in path_resolved.items()
        }

    resolved: dict[str, list[_Span]] = {}
    for key, original in string_values.items():
        if key in file_texts:
            resolved[key] = _spans_from_text(file_texts[key], True)
            continue
        if not original or "{{" not in original:
            resolved[key] = _spans_from_text(original, False)
            continue
        try:
            resolved[key] = _expand_template(
                original,
                string_values,
                file_texts,
                set(),
                0,
            )
        except ValueError as exc:
            logger.warning(f"变量 {key} 二级嵌套展开失败: {exc}")
            resolved[key] = _spans_from_text(
                path_resolved.get(key, original),
                False,
            )
    return resolved


def _collection_source(
    key: str,
    string_values: dict[str, str],
    file_texts: dict[str, str],
    resolved: dict[str, list[_Span]],
) -> tuple[str, bool]:
    """找到列表或字典要解析的原文。

    整段别名如果最终就是某个 file 变量，原文是文件正文，提取结果保持字面量。
    """
    seen: set[str] = set()
    current = key
    while True:
        if current in seen:
            return _render_spans(resolved.get(key, [])), False
        seen.add(current)
        if current in file_texts:
            return file_texts[current], True
        original = string_values.get(current)
        if original is None:
            return _render_spans(resolved.get(key, [])), False
        match = _PLACEHOLDER_RE.fullmatch(original.strip())
        if match and (
            match.group(1) in string_values or match.group(1) in file_texts
        ):
            current = match.group(1)
            continue
        return original, False


def _expand_or_raw(
    text: str,
    string_values: dict[str, str],
    file_texts: dict[str, str],
) -> list[_Span]:
    try:
        return _expand_template(text, string_values, file_texts, set(), 0)
    except ValueError:
        return _spans_from_text(text, False)


def _load_json_value(
    text: str,
    is_file: bool,
    string_values: dict[str, str],
    file_texts: dict[str, str],
) -> object | None:
    """解析 list/dict。文件正文只解码一次，不再按模板展开。"""
    ok, parsed = _try_parse_json(text)
    if ok:
        return parsed
    if is_file:
        return None
    expanded = _expand_or_raw(text, string_values, file_texts)
    if expanded and all(not literal for _text, literal in expanded):
        ok, parsed = _try_parse_json(_render_spans(expanded))
        if ok:
            return parsed
    return None


def _value_spans(
    value: object,
    is_file: bool,
    string_values: dict[str, str],
    file_texts: dict[str, str],
) -> list[_Span]:
    if isinstance(value, str):
        if is_file:
            return _spans_from_text(value, True)
        return _expand_or_raw(value, string_values, file_texts)
    return _spans_from_text(str(value), is_file)


def _strip_line(spans: list[_Span]) -> list[_Span]:
    spans = [(text, literal) for text, literal in spans if text]
    if not spans:
        return []
    text, literal = spans[0]
    spans[0] = (text.lstrip(), literal)
    text, literal = spans[-1]
    spans[-1] = (text.rstrip(), literal)
    return _merge_spans(spans)


def _split_lines(spans: list[_Span]) -> list[list[_Span]]:
    lines: list[list[_Span]] = [[]]
    for text, literal in spans:
        parts = text.split("\n")
        for index, part in enumerate(parts):
            if part:
                lines[-1].append((part, literal))
            if index < len(parts) - 1:
                lines.append([])
    kept: list[list[_Span]] = []
    for line in lines:
        stripped = _strip_line(line)
        if _render_spans(stripped):
            kept.append(stripped)
    return kept


def _index_text(idx_ref: str, resolved: dict[str, list[_Span]]) -> str:
    if idx_ref in resolved:
        return _render_spans(resolved[idx_ref])
    return idx_ref


def _list_replacement(
    var_key: str,
    idx_ref: str,
    resolved: dict[str, list[_Span]],
    string_values: dict[str, str],
    file_texts: dict[str, str],
) -> list[_Span]:
    idx_str = _index_text(idx_ref, resolved)
    try:
        idx_val = int(idx_str)
    except ValueError as exc:
        raise ValueError(f"列表索引不是有效数字: {var_key}[{idx_str}]") from exc

    text, is_file = _collection_source(
        var_key,
        string_values,
        file_texts,
        resolved,
    )
    parsed = _load_json_value(text, is_file, string_values, file_texts)
    if isinstance(parsed, list):
        if not 0 <= idx_val < len(parsed):
            raise ValueError(
                f"列表索引越界: {var_key}[{idx_val}] (len={len(parsed)})"
            )
        return _value_spans(
            parsed[idx_val],
            is_file,
            string_values,
            file_texts,
        )
    if parsed is not None:
        raise ValueError(f"变量 {var_key} 不是列表类型")

    line_spans = (
        _spans_from_text(text, True)
        if is_file
        else _expand_or_raw(text, string_values, file_texts)
    )
    if "\n" not in _render_spans(line_spans):
        raise ValueError(f"变量 {var_key} 不是列表类型")
    lines = _split_lines(line_spans)
    if not 0 <= idx_val < len(lines):
        raise ValueError(
            f"变量 {var_key} 按行分割后索引 {idx_val} 越界 "
            f"(len={len(lines)})"
        )
    return lines[idx_val]


def _dict_replacement(
    var_key: str,
    dict_key: str,
    resolved: dict[str, list[_Span]],
    string_values: dict[str, str],
    file_texts: dict[str, str],
) -> list[_Span]:
    text, is_file = _collection_source(
        var_key,
        string_values,
        file_texts,
        resolved,
    )
    parsed = _load_json_value(text, is_file, string_values, file_texts)
    if parsed is None:
        raise ValueError(f"变量 {var_key} 不是字典类型（无法解析为 JSON）")
    if not isinstance(parsed, dict):
        raise ValueError(f"变量 {var_key} 不是字典类型")
    return _value_spans(
        parsed.get(dict_key, ""),
        is_file,
        string_values,
        file_texts,
    )


def _collect_matches(doc: list[_Span], pattern: re.Pattern[str]) -> list[re.Match[str]]:
    found: list[re.Match[str]] = []
    for text, literal in doc:
        if literal:
            continue
        found.extend(pattern.finditer(text))
    return found


def _replace_token(
    doc: list[_Span],
    token: str,
    replacement: list[_Span],
) -> list[_Span]:
    """替换非文件片段中的占位符。

    文件正文单独成段，不能和左右模板拼成新的占位符，也不能被后续替换改写。
    """
    updated: list[_Span] = []
    for text, literal in doc:
        if literal or token not in text:
            updated.append((text, literal))
            continue
        parts = text.split(token)
        for index, part in enumerate(parts):
            if part:
                updated.append((part, False))
            if index < len(parts) - 1:
                updated.extend(replacement)
    return _merge_spans(updated)


def _apply_document(
    content: str,
    resolved: dict[str, list[_Span]],
    string_values: dict[str, str],
    file_texts: dict[str, str],
) -> str:
    doc: list[_Span] = [(content, False)]
    for match in _collect_matches(doc, _NESTED_LIST_RE):
        var_key = match.group(1)
        if var_key not in resolved:
            continue
        doc = _replace_token(
            doc,
            match.group(0),
            _list_replacement(
                var_key,
                match.group(2),
                resolved,
                string_values,
                file_texts,
            ),
        )
    for match in _collect_matches(doc, _NESTED_DICT_RE):
        var_key = match.group(1)
        if var_key not in resolved:
            continue
        doc = _replace_token(
            doc,
            match.group(0),
            _dict_replacement(
                var_key,
                match.group(2),
                resolved,
                string_values,
                file_texts,
            ),
        )
    for match in _collect_matches(doc, _PLACEHOLDER_RE):
        key = match.group(1)
        if key not in resolved:
            continue
        doc = _replace_token(doc, match.group(0), resolved[key])
    return _render_spans(doc)


async def resolve_placeholders(
    content: str,
    values: dict[str, object],
    variables: list | None = None,
    shared_ws: str = "",
) -> str:
    """展开模板中的普通变量、列表/字典表达式和 file 变量。

    file 变量先按声明展开路径，再读取 workspace 内的文件。读到的正文按字面量插入。
    JSON 解码、按字段或下标提取、以及和相邻模板拼接，都不会把这份正文重新当成模板。
    解码得到的字符按原样保留。textarea 多层别名、字典字段和列表元素只要最终带出的是
    这份正文，也按同一规则处理。普通变量仍然可以嵌套。未知占位符保留原样，不阻止
    同一模板中后续已知变量展开。
    """
    if not content or not values:
        return content

    string_values = {
        key: _placeholder_text(value)
        for key, value in values.items()
    }
    path_resolved = _resolved_declared_values(string_values)
    file_texts: dict[str, str] = {}
    if shared_ws:
        for key, required in _file_requirements(variables).items():
            if key not in path_resolved:
                continue
            file_texts[key] = await _read_file_variable(
                key,
                path_resolved[key],
                required,
                shared_ws,
            )

    resolved = _content_spans(string_values, path_resolved, file_texts)
    return _apply_document(content, resolved, string_values, file_texts)
