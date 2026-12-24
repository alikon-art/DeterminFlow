"""Host-local implementation of the execution environment seam."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from src.core.execution.contracts import (
    CommandResult,
    DirectoryResolution,
    LocalExecutionSettings,
)
from src.core.execution.local_git import LocalGitMixin
from src.core.execution.local_process import LocalProcessMixin
from src.core.execution.local_terminal import LocalTerminalMixin
from src.core.execution.local_upload import LocalUploadMixin
from src.core.process_groups import (
    ProcessAborted,
    communicate_owned_process,
    spawn_owned_process,
)
from src.core.tool_execution import ToolExecutionTimeout

logger = logging.getLogger(__name__)

RunIO = Callable[..., Awaitable[Any]]


def validate_and_resolve_path(
    workspace_path: str, relative_path: str, *, path_sandbox_enabled: bool
) -> tuple[bool, str, Path | None]:
    """验证路径并解析为安全绝对路径。

    Returns:
        (success, error_message, resolved_path)
    """
    if not workspace_path:
        return False, "未配置 workspace 路径", None

    workspace = Path(workspace_path).resolve()
    if not workspace.exists():
        return False, f"Workspace 路径不存在: {workspace}", None

    # 路径沙箱关闭：允许绝对路径，但仍拒绝敏感系统路径
    if not path_sandbox_enabled:
        if os.path.isabs(relative_path):
            resolved = Path(relative_path).resolve()
        else:
            resolved = (workspace / relative_path).resolve()
        # 基本安全检查：拒绝访问敏感系统目录（使用 Path.is_relative_to 做目录边界检查）
        _SENSITIVE_DIRS = (
            Path("/etc"), Path("/proc"), Path("/sys"),
            Path("/dev"), Path("/boot"), Path("/root"),
        )
        for sensitive_dir in _SENSITIVE_DIRS:
            if resolved == sensitive_dir or resolved.is_relative_to(sensitive_dir):
                return False, f"沙箱关闭时仍禁止访问系统敏感路径: {resolved}", None
        logger.debug(f"沙箱关闭，允许路径访问: {resolved}")
        return True, "", resolved

    # 拒绝绝对路径
    if os.path.isabs(relative_path):
        return False, f"不允许使用绝对路径: {relative_path}", None

    # 路径穿越检测
    resolved = (workspace / relative_path).resolve()
    try:
        resolved.relative_to(workspace)
    except ValueError:
        return False, f"路径穿越检测失败: {relative_path}", None

    # 符号链接逃逸检测
    real_path = Path(os.path.realpath(str(resolved)))
    try:
        real_path.relative_to(workspace)
    except ValueError:
        return False, "符号链接逃逸: 真实路径不在 workspace 内", None

    return True, "", resolved


def _check_file_size(path: Path, max_file_size: int) -> tuple[bool, str]:
    """检查文件大小"""
    max_size = max_file_size
    if path.exists() and path.is_file():
        size = path.stat().st_size
        if size > max_size:
            return False, f"文件大小 {size} bytes 超过限制 {max_size} bytes"
    return True, ""


_MAX_RIPGREP_RESULTS = 100


def _search_with_ripgrep(
    search_dir: Path, regex: str, file_pattern: str, workspace_path: str
) -> str | None:
    """使用 ripgrep 搜索，不可用时返回 None"""
    try:
        cmd = ["rg", "--json", "-e", regex]
        if file_pattern:
            cmd.extend(["-g", file_pattern])
        cmd.append(str(search_dir))

        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=30, encoding="utf-8"
        )

        if result.returncode not in (0, 1):  # 1 = no matches
            return None

        matches: list[dict] = []
        total = 0
        workspace = Path(workspace_path).resolve()
        for line in result.stdout.strip().split("\n"):
            if not line:
                continue
            try:
                data = json.loads(line)
                if data.get("type") == "match":
                    total += 1
                    if len(matches) < _MAX_RIPGREP_RESULTS:
                        match_data = data["data"]
                        file_path = Path(match_data["path"]["text"])
                        try:
                            rel_path = str(file_path.relative_to(workspace))
                        except ValueError:
                            rel_path = str(file_path)
                        line_number = match_data["line_number"]
                        line_text = match_data["lines"]["text"].rstrip()
                        if len(line_text) > 500:
                            line_text = line_text[:500] + "..."
                        matches.append(
                            {
                                "file": rel_path,
                                "line": line_number,
                                "content": line_text,
                            }
                        )
            except (json.JSONDecodeError, KeyError):
                continue

        return json.dumps(
            {
                "matches": matches,
                "total": total,
                "engine": "ripgrep",
            },
            ensure_ascii=False,
        )

    except FileNotFoundError:
        return None
    except subprocess.TimeoutExpired:
        return json.dumps({"error": "搜索超时"}, ensure_ascii=False)


def _search_with_python(
    search_dir: Path, regex: str, file_pattern: str, workspace_path: str
) -> str:
    """Python 正则搜索降级实现"""
    import fnmatch

    skip_dirs = _SKIP_DIRS
    pattern = re.compile(regex)
    matches: list[dict] = []
    workspace = Path(workspace_path).resolve()
    max_results = 100

    for root, dirs, files in os.walk(search_dir):
        dirs[:] = [d for d in sorted(dirs) if d not in skip_dirs]
        for fname in files:
            if file_pattern and not fnmatch.fnmatch(fname, file_pattern):
                continue
            fpath = Path(root) / fname
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    for i, line in enumerate(f, 1):
                        if pattern.search(line):
                            try:
                                rel = str(fpath.relative_to(workspace))
                            except ValueError:
                                rel = str(fpath)
                            text = line.rstrip()
                            if len(text) > 500:
                                text = text[:500] + "..."
                            matches.append(
                                {"file": rel, "line": i, "content": text}
                            )
                            if len(matches) >= max_results:
                                break
            except (OSError, UnicodeDecodeError):
                continue
            if len(matches) >= max_results:
                break
        if len(matches) >= max_results:
            break

    return json.dumps(
        {"matches": matches, "total": len(matches), "engine": "python"},
        ensure_ascii=False,
    )


def _extract_definitions(content: str, suffix: str) -> list[dict]:
    """通过正则提取代码定义"""
    definitions: list[dict] = []
    lines = content.split("\n")
    patterns = _get_patterns_for_suffix(suffix)

    for i, line in enumerate(lines, 1):
        for compiled_pattern, kind in patterns:
            match = compiled_pattern.match(line)
            if match:
                name = match.group(1) if match.groups() else ""
                definitions.append(
                    {
                        "line": i,
                        "kind": kind,
                        "name": name,
                        "text": line.rstrip()[:200],
                    }
                )
                break

    return definitions


def _get_patterns_for_suffix(suffix: str) -> list[tuple[re.Pattern, str]]:
    """根据文件后缀返回匹配模式"""
    if suffix in (".py",):
        return [
            (re.compile(r"^(?:async\s+)?def\s+(\w+)"), "function"),
            (re.compile(r"^class\s+(\w+)"), "class"),
        ]
    elif suffix in (".js", ".jsx", ".ts", ".tsx", ".mjs"):
        return [
            (
                re.compile(
                    r"^\s*(?:export\s+)?(?:async\s+)?function\s+(\w+)"
                ),
                "function",
            ),
            (re.compile(r"^\s*(?:export\s+)?class\s+(\w+)"), "class"),
            (
                re.compile(
                    r"^\s*(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?\("
                ),
                "function",
            ),
            (
                re.compile(
                    r"^\s*(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?(?:function|\()"
                ),
                "function",
            ),
            (re.compile(r"^\s*(?:export\s+)?interface\s+(\w+)"), "interface"),
            (re.compile(r"^\s*(?:export\s+)?type\s+(\w+)"), "type"),
            (re.compile(r"^\s*(?:export\s+)?enum\s+(\w+)"), "enum"),
        ]
    elif suffix in (".java", ".kt"):
        return [
            (
                re.compile(
                    r"^\s*(?:public|private|protected)?\s*(?:static\s+)?(?:abstract\s+)?class\s+(\w+)"
                ),
                "class",
            ),
            (
                re.compile(
                    r"^\s*(?:public|private|protected)?\s*(?:static\s+)?interface\s+(\w+)"
                ),
                "interface",
            ),
            (
                re.compile(
                    r"^\s*(?:public|private|protected)?\s*(?:static\s+)?(?:abstract\s+)?(?:\w+\s+)+(\w+)\s*\("
                ),
                "method",
            ),
        ]
    elif suffix in (".go",):
        return [
            (
                re.compile(r"^func\s+(?:\(\w+\s+\*?\w+\)\s+)?(\w+)"),
                "function",
            ),
            (re.compile(r"^type\s+(\w+)\s+struct"), "struct"),
            (re.compile(r"^type\s+(\w+)\s+interface"), "interface"),
        ]
    elif suffix in (".rs",):
        return [
            (re.compile(r"^\s*(?:pub\s+)?fn\s+(\w+)"), "function"),
            (re.compile(r"^\s*(?:pub\s+)?struct\s+(\w+)"), "struct"),
            (re.compile(r"^\s*(?:pub\s+)?enum\s+(\w+)"), "enum"),
            (re.compile(r"^\s*(?:pub\s+)?trait\s+(\w+)"), "trait"),
            (re.compile(r"^\s*impl\s+(\w+)"), "impl"),
        ]
    elif suffix in (".c", ".h", ".cpp", ".hpp", ".cc"):
        return [
            (
                re.compile(
                    r"^\s*(?:static\s+)?(?:inline\s+)?(?:\w+\s+)+(\w+)\s*\("
                ),
                "function",
            ),
            (re.compile(r"^\s*(?:typedef\s+)?struct\s+(\w+)"), "struct"),
            (re.compile(r"^\s*class\s+(\w+)"), "class"),
            (re.compile(r"^\s*namespace\s+(\w+)"), "namespace"),
        ]
    else:
        return []


# SEARCH/REPLACE 块正则：匹配 <<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE
_SEARCH_REPLACE_PATTERN = re.compile(
    r"<<<<<<< SEARCH\s*\n(.*?)\n?=======\s*\n(.*?)\n?>>>>>>> REPLACE",
    re.DOTALL,
)

_SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "dist", "build",
    ".next", ".turbo", "target",
}
_MAX_DIR_ENTRIES = 500


def _walk_directory(
    abs_path: Path,
    workspace: Path,
    recursive: bool = True,
    include_dirs: bool = False,
    skip_hidden: bool = False,
    file_filter=None,
    max_entries: int = _MAX_DIR_ENTRIES,
) -> list[str]:
    """通用目录遍历：返回相对路径列表。

    Args:
        abs_path: 要遍历的目录绝对路径
        workspace: 工作区根路径，用于计算相对路径
        recursive: 是否递归遍历
        include_dirs: 是否在结果中包含目录（以 / 结尾）
        skip_hidden: 是否跳过 . 开头的文件/目录
        file_filter: 可选 `(filename: str) -> bool` 文件名过滤函数
        max_entries: 最大返回条目数
    """
    entries: list[str] = []

    def _to_rel(full: Path) -> str:
        try:
            return str(full.relative_to(workspace))
        except ValueError:
            return str(full)

    if recursive:
        for root, dirs, files in os.walk(abs_path):
            dirs[:] = [d for d in sorted(dirs)
                       if d not in _SKIP_DIRS and (not skip_hidden or not d.startswith("."))]
            if include_dirs:
                for d in dirs:
                    entries.append(_to_rel(Path(root) / d) + "/")
                    if len(entries) >= max_entries:
                        break
            for fname in sorted(files):
                if skip_hidden and fname.startswith("."):
                    continue
                if file_filter and not file_filter(fname):
                    continue
                entries.append(_to_rel(Path(root) / fname))
                if len(entries) >= max_entries:
                    break
            if len(entries) >= max_entries:
                break
    else:
        for item in sorted(abs_path.iterdir()):
            if skip_hidden and item.name.startswith("."):
                continue
            is_dir = item.is_dir()
            if is_dir:
                if item.name in _SKIP_DIRS:
                    continue
                if include_dirs:
                    entries.append(_to_rel(item) + "/")
            else:
                if file_filter and not file_filter(item.name):
                    continue
                entries.append(_to_rel(item))
            if len(entries) >= max_entries:
                break

    return entries


class LocalExecutionEnvironment(
    LocalProcessMixin,
    LocalGitMixin,
    LocalTerminalMixin,
    LocalUploadMixin,
):
    """Execute file tools and shell commands directly on the local host."""

    def __init__(self, settings: LocalExecutionSettings, *, run_io: RunIO) -> None:
        self._settings = settings
        self._run_io = run_io

    async def read_file(self, path: str, offset: int = 0, limit: int = 0) -> str:
        """读取文件内容，支持行范围读取。"""
        workspace_path = self._settings.workspace_path
        ok, err, abs_path = validate_and_resolve_path(
            workspace_path, path, path_sandbox_enabled=self._settings.path_sandbox_enabled
        )
        if not ok:
            return json.dumps({"error": err}, ensure_ascii=False)
        if not abs_path.exists():
            return json.dumps({"error": f"文件不存在: {path}"}, ensure_ascii=False)
        if not abs_path.is_file():
            return json.dumps({"error": f"不是文件: {path}"}, ensure_ascii=False)
        ok, err = _check_file_size(abs_path, self._settings.max_file_size)
        if not ok:
            return json.dumps({"error": err}, ensure_ascii=False)

        def _do_read():
            with open(abs_path, "rb") as f:
                chunk = f.read(8192)
            is_binary = b"\x00" in chunk
            if is_binary:
                return (True, json.dumps(
                    {"error": f"二进制文件不支持读取: {path}"}, ensure_ascii=False
                ))
            with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            return (False, lines)

        try:
            is_binary, result_or_lines = await self._run_io(_do_read)
            if is_binary:
                return result_or_lines
            lines = result_or_lines
            total_lines = len(lines)

            if offset > 0 or limit > 0:
                start = max(0, offset)
                end = start + limit if limit > 0 else total_lines
                selected = lines[start:end]
                numbered = [f"{i:6d}:{line.rstrip()}" for i, line in enumerate(selected, start=start + 1)]
                content = "\n".join(numbered)
                return json.dumps(
                    {"content": content, "total_lines": total_lines,
                     "showing": f"lines {start + 1}-{min(end, total_lines)}"},
                    ensure_ascii=False,
                )
            else:
                numbered = [f"{i:6d}:{line.rstrip()}" for i, line in enumerate(lines, start=1)]
                content = "\n".join(numbered)
                return json.dumps(
                    {"content": content, "total_lines": total_lines},
                    ensure_ascii=False,
                )
        except ToolExecutionTimeout:
            raise
        except Exception as e:
            return json.dumps({"error": f"读取文件失败: {str(e)}"}, ensure_ascii=False)

    async def write_to_file(self, path: str, content: str) -> str:
        """创建或覆盖整个文件。"""
        workspace_path = self._settings.workspace_path
        ok, err, abs_path = validate_and_resolve_path(
            workspace_path, path, path_sandbox_enabled=self._settings.path_sandbox_enabled
        )
        if not ok:
            return json.dumps({"error": err}, ensure_ascii=False)
        def _do_write():
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            with open(abs_path, "w", encoding="utf-8", newline="") as f:
                f.write(content)
            return len(content.encode("utf-8"))

        try:
            bytes_written = await self._run_io(_do_write)
            return json.dumps(
                {"message": f"文件已写入: {path}", "bytes_written": bytes_written},
                ensure_ascii=False,
            )
        except ToolExecutionTimeout:
            raise
        except Exception as e:
            return json.dumps({"error": f"写入文件失败: {str(e)}"}, ensure_ascii=False)

    async def replace_in_file(self, path: str, old_str: str, new_str: str) -> str:
        """在文件中进行搜索替换编辑（精确字符串匹配）。"""
        workspace_path = self._settings.workspace_path
        ok, err, abs_path = validate_and_resolve_path(
            workspace_path, path, path_sandbox_enabled=self._settings.path_sandbox_enabled
        )
        if not ok:
            return json.dumps({"error": err}, ensure_ascii=False)
        if not abs_path.exists():
            return json.dumps({"error": f"文件不存在: {path}"}, ensure_ascii=False)
        ok, err = _check_file_size(abs_path, self._settings.max_file_size)
        if not ok:
            return json.dumps({"error": err}, ensure_ascii=False)

        def _do_replace():
            with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
                return f.read()

        try:
            original_content = await self._run_io(_do_replace)
        except ToolExecutionTimeout:
            raise
        except Exception as e:
            return json.dumps({"error": f"替换失败: {str(e)}"}, ensure_ascii=False)

        try:
            if old_str not in original_content:
                normalized_content = original_content.replace("\r\n", "\n")
                normalized_old = old_str.replace("\r\n", "\n")
                if normalized_old not in normalized_content:
                    return json.dumps(
                        {"error": "未找到要替换的文本"}, ensure_ascii=False
                    )
                # 归一化路径也需检查唯一性，防止 CRLF 差异绕过唯一性校验
                norm_count = normalized_content.count(normalized_old)
                if norm_count > 1:
                    return json.dumps(
                        {
                            "error": f"找到 {norm_count} 处匹配（归一化后），old_str 不唯一，请提供更多上下文使其唯一"
                        },
                        ensure_ascii=False,
                    )
                new_content = normalized_content.replace(
                    normalized_old, new_str.replace("\r\n", "\n"), 1
                )
            else:
                count = original_content.count(old_str)
                if count > 1:
                    return json.dumps(
                        {"error": f"找到 {count} 处匹配，old_str 不唯一，请提供更多上下文使其唯一"},
                        ensure_ascii=False,
                    )
                new_content = original_content.replace(old_str, new_str, 1)

            def _do_write():
                with open(abs_path, "w", encoding="utf-8", newline="") as f:
                    f.write(new_content)
            await self._run_io(_do_write)
            return json.dumps(
                {"message": f"文件已更新: {path}", "replacements": 1},
                ensure_ascii=False,
            )
        except ToolExecutionTimeout:
            raise
        except Exception as e:
            return json.dumps({"error": f"替换失败: {str(e)}"}, ensure_ascii=False)

    async def search_files(
        self, path: str, regex: str, file_pattern: str = ""
    ) -> str:
        """在文件内容中进行正则搜索（自动尝试 ripgrep，不可用则降级为 Python）。"""
        workspace_path = self._settings.workspace_path
        ok, err, abs_path = validate_and_resolve_path(
            workspace_path, path, path_sandbox_enabled=self._settings.path_sandbox_enabled
        )
        if not ok:
            return json.dumps({"error": err}, ensure_ascii=False)
        if not abs_path.exists():
            return json.dumps({"error": f"路径不存在: {path}"}, ensure_ascii=False)

        def _do_search():
            rg_results = _search_with_ripgrep(
                abs_path, regex, file_pattern, workspace_path
            )
            if rg_results is not None:
                return rg_results
            return _search_with_python(
                abs_path, regex, file_pattern, workspace_path
            )

        try:
            return await self._run_io(_do_search)
        except ToolExecutionTimeout:
            raise
        except Exception as e:
            return json.dumps({"error": f"搜索失败: {str(e)}"}, ensure_ascii=False)

    async def list_files(self, path: str, recursive: bool = True) -> str:
        """列出目录结构。"""
        workspace_path = self._settings.workspace_path
        ok, err, abs_path = validate_and_resolve_path(
            workspace_path, path, path_sandbox_enabled=self._settings.path_sandbox_enabled
        )
        if not ok:
            return json.dumps({"error": err}, ensure_ascii=False)
        if not abs_path.exists():
            return json.dumps({"error": f"路径不存在: {path}"}, ensure_ascii=False)
        if not abs_path.is_dir():
            return json.dumps({"error": f"不是目录: {path}"}, ensure_ascii=False)

        workspace = Path(workspace_path).resolve()

        def _do_list():
            return _walk_directory(
                abs_path, workspace, recursive=recursive, include_dirs=True,
            )

        try:
            entries = await self._run_io(_do_list)
            return json.dumps(
                {"entries": entries, "total": len(entries),
                 "truncated": len(entries) >= _MAX_DIR_ENTRIES},
                ensure_ascii=False,
            )
        except ToolExecutionTimeout:
            raise
        except Exception as e:
            return json.dumps({"error": f"列出目录失败: {str(e)}"}, ensure_ascii=False)

    async def list_code_definitions(self, path: str) -> str:
        """列出代码文件中的定义（函数、类、方法等）。"""
        workspace_path = self._settings.workspace_path
        ok, err, abs_path = validate_and_resolve_path(
            workspace_path, path, path_sandbox_enabled=self._settings.path_sandbox_enabled
        )
        if not ok:
            return json.dumps({"error": err}, ensure_ascii=False)
        if not abs_path.exists():
            return json.dumps({"error": f"文件不存在: {path}"}, ensure_ascii=False)
        ok, err = _check_file_size(abs_path, self._settings.max_file_size)
        if not ok:
            return json.dumps({"error": err}, ensure_ascii=False)

        def _do_parse():
            with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            suffix = abs_path.suffix.lower()
            return _extract_definitions(content, suffix)

        try:
            definitions = await self._run_io(_do_parse)
            return json.dumps(
                {"file": path, "definitions": definitions, "total": len(definitions)},
                ensure_ascii=False,
            )
        except ToolExecutionTimeout:
            raise
        except Exception as e:
            return json.dumps(
                {"error": f"解析代码定义失败: {str(e)}"}, ensure_ascii=False
            )

    async def apply_diff(self, path: str, diff: str) -> str:
        """使用 SEARCH/REPLACE 块格式对文件进行批量搜索替换编辑。"""
        workspace_path = self._settings.workspace_path
        ok, err, abs_path = validate_and_resolve_path(
            workspace_path, path, path_sandbox_enabled=self._settings.path_sandbox_enabled
        )
        if not ok:
            return json.dumps({"error": err}, ensure_ascii=False)
        if not abs_path.exists():
            return json.dumps({"error": f"文件不存在: {path}"}, ensure_ascii=False)
        ok, err = _check_file_size(abs_path, self._settings.max_file_size)
        if not ok:
            return json.dumps({"error": err}, ensure_ascii=False)

        def _do_read_diff():
            with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        try:
            original_content = await self._run_io(_do_read_diff)
        except ToolExecutionTimeout:
            raise
        except Exception as e:
            return json.dumps({"error": f"读取文件失败: {str(e)}"}, ensure_ascii=False)

        # 解析 SEARCH/REPLACE 块
        blocks = list(_SEARCH_REPLACE_PATTERN.finditer(diff))
        if not blocks:
            return json.dumps(
                {"error": "未找到有效的 SEARCH/REPLACE 块。"
                 "请使用格式: <<<<<<< SEARCH\\n原始代码\\n=======\\n新代码\\n>>>>>>> REPLACE"},
                ensure_ascii=False,
            )

        current_content = original_content
        results: list[dict] = []

        for idx, match in enumerate(blocks):
            search_text = match.group(1)
            replace_text = match.group(2)
            block_info = {"index": idx, "success": False, "message": ""}

            # 空搜索内容
            if not search_text.strip():
                block_info["message"] = f"第 {idx + 1} 块：SEARCH 部分为空，已跳过"
                results.append(block_info)
                continue

            # 1) 精确匹配
            if search_text in current_content:
                count = current_content.count(search_text)
                if count > 1:
                    block_info["message"] = (
                        f"第 {idx + 1} 块：SEARCH 文本匹配到 {count} 处，"
                        f"请提供更多上下文使其唯一"
                    )
                    results.append(block_info)
                    continue
                current_content = current_content.replace(search_text, replace_text, 1)
                block_info["success"] = True
                block_info["message"] = f"第 {idx + 1} 块：已应用"
                results.append(block_info)
                continue

            # 2) 宽松匹配（strip 首尾空白）
            search_stripped = search_text.strip()
            replace_stripped = replace_text.strip() if replace_text.strip() else ""
            if search_stripped and search_stripped in current_content:
                count = current_content.count(search_stripped)
                if count > 1:
                    block_info["message"] = (
                        f"第 {idx + 1} 块：经过宽松匹配后 SEARCH 文本仍匹配到 {count} 处，"
                        f"请提供更多上下文"
                    )
                    results.append(block_info)
                    continue
                current_content = current_content.replace(
                    search_stripped, replace_stripped if replace_stripped else replace_text, 1
                )
                block_info["success"] = True
                block_info["message"] = f"第 {idx + 1} 块：已应用（宽松匹配）"
                results.append(block_info)
                continue

            # 3) 正则模糊匹配：将 SEARCH 中所有连续空白替换为 \s+
            # 先将连续空白替换为占位符，再 escape 非空白部分，最后还原 \s+
            _WS_PLACEHOLDER = "\x00WS\x00"
            parts = re.split(r"(\s+)", search_text)
            escaped_parts = []
            for part in parts:
                if re.fullmatch(r"\s+", part):
                    escaped_parts.append(_WS_PLACEHOLDER)
                else:
                    escaped_parts.append(re.escape(part))
            fuzzy_pattern = "".join(escaped_parts).replace(_WS_PLACEHOLDER, r"\s+")
            try:
                fuzzy_re = re.compile(fuzzy_pattern)
                fmatch = fuzzy_re.search(current_content)
                if fmatch:
                    # 用实际匹配到的文本来替换
                    actual_match = fmatch.group(0)
                    current_content = current_content.replace(actual_match, replace_text, 1)
                    block_info["success"] = True
                    block_info["message"] = f"第 {idx + 1} 块：已应用（空白宽松匹配）"
                    results.append(block_info)
                    continue
            except re.error:
                pass

            # 4) 全部失败
            # 给出上下文帮助 LLM 修正
            first_line = search_text.strip().split("\n")[0][:80]
            block_info["message"] = (
                f"第 {idx + 1} 块：未找到 SEARCH 文本。"
                f"搜索起始内容: '{first_line}...'。"
                f"请使用 read_file 查看当前文件内容后重试。"
            )
            results.append(block_info)

        # 写回文件
        succeeded = sum(1 for r in results if r["success"])
        failed = len(results) - succeeded

        if succeeded > 0:
            def _do_apply_write():
                with open(abs_path, "w", encoding="utf-8", newline="") as f:
                    f.write(current_content)
            try:
                await self._run_io(_do_apply_write)
            except ToolExecutionTimeout:
                raise
            except Exception as e:
                return json.dumps({"error": f"写入文件失败: {str(e)}"}, ensure_ascii=False)

        return json.dumps(
            {
                "file": path,
                "blocks": results,
                "total": len(results),
                "succeeded": succeeded,
                "failed": failed,
            },
            ensure_ascii=False,
        )

    async def search_file(
        self, path: str, pattern: str, recursive: bool = True, caseSensitive: bool = False
    ) -> str:
        """按文件名 glob 模式搜索文件。"""
        import fnmatch

        workspace_path = self._settings.workspace_path
        ok, err, abs_path = validate_and_resolve_path(
            workspace_path, path, path_sandbox_enabled=self._settings.path_sandbox_enabled
        )
        if not ok:
            return json.dumps({"error": err}, ensure_ascii=False)
        if not abs_path.exists():
            return json.dumps({"error": f"路径不存在: {path}"}, ensure_ascii=False)
        if not abs_path.is_dir():
            return json.dumps({"error": f"不是目录: {path}"}, ensure_ascii=False)

        workspace = Path(workspace_path).resolve()
        match_pattern = pattern if caseSensitive else pattern.lower()

        def _file_filter(fname: str) -> bool:
            name = fname if caseSensitive else fname.lower()
            return fnmatch.fnmatch(name, match_pattern)

        def _do_search_file():
            return _walk_directory(
                abs_path, workspace, recursive=recursive,
                skip_hidden=True, file_filter=_file_filter,
            )

        try:
            entries = await self._run_io(_do_search_file)
            return json.dumps(
                {"matches": entries, "total": len(entries),
                 "truncated": len(entries) >= _MAX_DIR_ENTRIES, "pattern": pattern},
                ensure_ascii=False,
            )
        except ToolExecutionTimeout:
            raise
        except Exception as e:
            return json.dumps({"error": f"搜索文件失败: {str(e)}"}, ensure_ascii=False)

    async def resolve_directory(self, cwd: str) -> DirectoryResolution:
        workspace_path = self._settings.workspace_path
        if not workspace_path:
            return DirectoryResolution(ok=False, error="未配置 workspace 路径")

        workspace = Path(workspace_path).resolve()

        # 确定工作目录
        if cwd:
            ok, err, work_dir = validate_and_resolve_path(
                workspace_path, cwd, path_sandbox_enabled=self._settings.path_sandbox_enabled
            )
            if not ok:
                return DirectoryResolution(ok=False, error=err)
        else:
            work_dir = workspace

        return DirectoryResolution(ok=True, directory=str(work_dir))

    async def run_shell(
        self,
        command: str,
        *,
        directory: str,
        timeout: float,
        abort_requested: Callable[[], bool] | None,
    ) -> CommandResult:
        try:
            options = {}
            if sys.platform == "win32":
                options["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            process = await spawn_owned_process(
                command,
                shell=True,
                cwd=directory,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **options,
            )
            stdout, stderr = await communicate_owned_process(
                process, timeout=timeout, abort_requested=abort_requested,
            )
            return CommandResult(
                exit_code=process.returncode,
                stdout=stdout if stdout is not None else b"",
                stderr=stderr if stderr is not None else b"",
            )
        except ProcessAborted:
            return CommandResult(aborted=True)
        except TimeoutError as exc:
            partial_stdout = getattr(exc, "output", None)
            partial_stderr = getattr(exc, "stderr", None)
            return CommandResult(
                timed_out=True,
                stdout=partial_stdout if partial_stdout is not None else b"",
                stderr=partial_stderr if partial_stderr is not None else b"",
            )
        except Exception as e:
            return CommandResult(error=str(e))
