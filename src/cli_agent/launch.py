"""Core 的 CLI 二进制解析，保留现有探测和挂接错误码。"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.extension_api import SessionRuntimeDeclaration


_CLI_SEARCH_DIRS = ("~/.local/bin", "/opt/homebrew/bin", "/usr/local/bin")


class CliRuntimeUnavailable(RuntimeError):
    """本机没有可用的 CLI 二进制或 Provider 配置不完整。"""

    code = "cli_runtime_unavailable"


def normalize_cli_path(value: str | None) -> str:
    """校验手填路径的格式，文件检查留到实际解析时。"""
    path = os.path.expanduser((value or "").strip())
    if path and not os.path.isabs(path):
        raise ValueError("CLI 路径必须是绝对路径")
    return path


def _is_executable_file(path: str | Path) -> bool:
    return os.path.isfile(path) and os.access(path, os.X_OK)


def resolve_cli_path(
    provider: dict[str, Any] | None, executables: tuple[str, ...] = (),
) -> str:
    provider = provider or {}
    explicit = str(provider.get("cli_path") or "").strip()
    if explicit:
        try:
            path = normalize_cli_path(explicit)
            if _is_executable_file(path):
                return path
            if not os.path.exists(path):
                raise CliRuntimeUnavailable(f"CLI 路径不存在: {path}")
        except (OSError, ValueError) as error:
            raise CliRuntimeUnavailable(str(error)) from error
        raise CliRuntimeUnavailable("CLI 路径不是可执行文件")

    cli = str(provider.get("cli") or "").strip()
    if not cli and not executables:
        raise CliRuntimeUnavailable("缺少本机 CLI 标识")
    for executable in executables or (cli,):
        found = shutil.which(executable)
        if found and _is_executable_file(found):
            return str(Path(found).absolute())
        for directory in _CLI_SEARCH_DIRS:
            path = Path(os.path.expanduser(directory)) / executable
            if _is_executable_file(path):
                return str(path)
    raise CliRuntimeUnavailable(f"本机未找到 CLI 二进制: {cli}")


def resolve_cli_provider(
    declaration: SessionRuntimeDeclaration, provider_id: str, cli_path: str,
) -> dict[str, str]:
    cli = declaration.cli or ""
    path = resolve_cli_path({"cli": cli, "cli_path": cli_path}, getattr(declaration, "executables", ()))
    return {"cli": cli, "cli_path": path, "provider_id": provider_id}
