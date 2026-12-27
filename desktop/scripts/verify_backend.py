"""Verify the staged defaults and the frozen backend before anything wraps them."""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from desktop.scripts.build_backend import (
    is_license_text,
    normalized_name,
    supplied_license,
)
from desktop.scripts.install_macos_build_dependencies import CLAUDE_AGENT_SDK
from desktop.scripts.stage_defaults import SENSITIVE_KEYS
from src.plugin_system.release import load_release_plugin
from src.plugin_system.store import PluginStore

LOGGER = logging.getLogger("desktop.verify_backend")
CLAUDE_AGENT_SDK_VERSION = CLAUDE_AGENT_SDK.split("==")[1]
_NOTICE_ROW = re.compile(r"^\| *([A-Za-z0-9._-]+) *\| *([0-9][^ |]*) *\|[^|]*\| *<https?://[^|]*\|$", re.MULTILINE)


def _inspect_secrets(value: Any, location: str) -> list[str]:
    findings: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_location = f"{location}.{key}"
            if (
                key.lower() in SENSITIVE_KEYS
                and isinstance(child, str)
                and child
                and not (child.startswith("${") and child.endswith("}"))
            ):
                findings.append(child_location)
            findings.extend(_inspect_secrets(child, child_location))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            findings.extend(_inspect_secrets(child, f"{location}[{index}]"))
    return findings


def verify_defaults(config_dir: Path) -> None:
    required = {
        "extensions.json",
        "mcp_servers.json",
        "models_config.example.json",
        "models_config.json",
        "plugin-sources.json",
    }
    names = {path.name for path in config_dir.glob("*.json")}
    missing = required - names
    if missing:
        raise RuntimeError(f"桌面默认配置缺失: {', '.join(sorted(missing))}")

    findings: list[str] = []
    combined = ""
    for path in sorted(config_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        findings.extend(_inspect_secrets(payload, path.name))
        combined += path.read_text(encoding="utf-8")
    if findings:
        raise RuntimeError(f"桌面默认配置包含明文凭据: {', '.join(findings)}")
    forbidden = ("ssh://git@localhost", "AI Company Core")
    leaked = [item for item in forbidden if item in combined]
    if leaked:
        raise RuntimeError(f"桌面默认配置包含私有边界内容: {', '.join(leaked)}")


def verify_bundled_plugins(snapshot_dir: Path) -> list[str]:
    if not snapshot_dir.is_dir():
        raise RuntimeError(f"桌面 Full Plugin 快照不存在: {snapshot_dir}")
    metadata_path = snapshot_dir / "release-plugins.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        plugin_ids = sorted(metadata["plugins"])
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise RuntimeError("桌面 Full Plugin 快照元数据无效") from error
    if not plugin_ids:
        raise RuntimeError("桌面 Full Plugin 快照不能为空")
    store = PluginStore(snapshot_dir)
    if sorted(store.read_lock()) != plugin_ids:
        raise RuntimeError("桌面 Full Plugin 快照锁与元数据不一致")
    for plugin_id in plugin_ids:
        store.verify(plugin_id)
        load_release_plugin(snapshot_dir, plugin_id)
    LOGGER.info("桌面 Full Plugin 快照验证通过: %s", ", ".join(plugin_ids))
    return plugin_ids


def verify_claude_agent_sdk_files(backend_dir: Path) -> None:
    """Require the package metadata and refuse the Claude Code program the package brings along."""
    bundled = sorted(
        path.relative_to(backend_dir).as_posix()
        for path in backend_dir.rglob("*")
        if "_bundled" in path.relative_to(backend_dir).parts
    )
    if bundled:
        raise RuntimeError(f"桌面后端包含 claude-agent-sdk 自带的程序，不能分发: {', '.join(bundled)}")
    metadata_dir = backend_dir / "_internal" / f"claude_agent_sdk-{CLAUDE_AGENT_SDK_VERSION}.dist-info"
    for name in ("METADATA", "licenses/LICENSE"):
        if not (metadata_dir / name).is_file():
            raise RuntimeError(f"桌面后端缺少 claude-agent-sdk 的包信息: {metadata_dir / name}")


def _run_script(backend: Path, code: str) -> subprocess.CompletedProcess[str]:
    """Run code inside the packaged program, where its modules live in an archive."""
    with tempfile.TemporaryDirectory(prefix="determinflow-verify-") as directory:
        script = Path(directory) / "backend_check.py"
        script.write_text(code, encoding="utf-8")
        return subprocess.run(
            [str(backend), str(script)], capture_output=True, text=True, errors="replace", timeout=120, check=False,
        )


def verify_claude_agent_sdk_modules(backend: Path) -> None:
    result = _run_script(
        backend,
        "import claude_agent_sdk, claude_agent_sdk.types\n"
        "from importlib import metadata\n"
        "print(metadata.version('claude-agent-sdk'))\n",
    )
    if result.returncode != 0 or result.stdout.strip() != CLAUDE_AGENT_SDK_VERSION:
        raise RuntimeError(
            f"桌面后端不能导入 claude-agent-sdk {CLAUDE_AGENT_SDK_VERSION}: {result.stdout}{result.stderr[-2000:]}"
        )


def verify_image_support(backend: Path) -> None:
    """Tool images need Pillow with its PNG and JPEG codecs."""
    result = _run_script(
        backend,
        "import io\n"
        "import PIL.Image\n"
        "for kind in ('PNG', 'JPEG'):\n"
        "    data = io.BytesIO()\n"
        "    PIL.Image.new('RGB', (8, 6), (200, 40, 40)).save(data, kind)\n"
        "    image = PIL.Image.open(io.BytesIO(data.getvalue()))\n"
        "    image.load()\n"
        "    print(image.format, *image.size)\n",
    )
    if result.returncode != 0 or result.stdout.splitlines() != ["PNG 8 6", "JPEG 8 6"]:
        raise RuntimeError(f"桌面后端不能读写 PNG 和 JPEG 图片: {result.stdout}{result.stderr[-2000:]}")


def verify_python_license(backend_dir: Path) -> None:
    path = backend_dir / "_internal" / "licenses" / "python" / "LICENSE.txt"
    if not path.is_file() or "PYTHON SOFTWARE FOUNDATION LICENSE" not in path.read_text(encoding="utf-8"):
        raise RuntimeError(f"桌面后端缺少 Python 的许可证全文: {path}")
    third_party = backend_dir / "_internal" / "licenses" / "python" / "THIRD_PARTY_LICENSES.txt"
    if not third_party.is_file():
        raise RuntimeError(f"桌面后端缺少 Python 静态链接第三方库的许可证全文: {third_party}")
    content = third_party.read_text(encoding="utf-8")
    required = ("OpenSSL", "Apache License", "bzip2", "Expat", "libffi", "mpdecimal", "SQLite")
    missing = [item for item in required if item not in content]
    if missing:
        raise RuntimeError(f"桌面后端 Python 第三方库许可证全文缺少条目 ({', '.join(missing)}): {third_party}")


def verify_lgpl_pyte_files(backend_dir: Path) -> None:
    """Require LGPL pyte to remain replaceable .py files on disk and ship both LGPL-3.0 and GPL-3.0 texts."""
    internal = backend_dir / "_internal"
    source_init = internal / "pyte" / "__init__.py"
    if not source_init.is_file():
        raise RuntimeError(f"桌面后端未将 LGPL 组件 pyte 作为可替换源文件放置在磁盘上: {source_init}")
    infos = sorted(internal.glob("pyte-*.dist-info"))
    if len(infos) != 1:
        raise RuntimeError(f"桌面后端缺少或存在多个 pyte 包信息目录: {infos}")
    texts = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in sorted(infos[0].rglob("*"))
        if path.is_file() and is_license_text(path.relative_to(infos[0]).as_posix())
    )
    if "GNU LESSER GENERAL PUBLIC LICENSE" not in texts or "GNU GENERAL PUBLIC LICENSE" not in texts or (
        "END OF TERMS AND CONDITIONS" not in texts
    ):
        raise RuntimeError(f"桌面后端的 pyte 许可目录必须同时包含 LGPL-3.0 与 GNU GPL-3.0 全文: {infos[0]}")


def verify_license_texts(backend_dir: Path, notices: Path) -> None:
    """Require a license text for every packaged distribution, and those in the notices by version."""
    internal = backend_dir / "_internal"
    versions: dict[str, set[str]] = {}
    missing: set[str] = set()
    for info in sorted(internal.rglob("*.dist-info")):
        if "bundled-plugins" in info.relative_to(internal).parts:
            continue
        if not (info / "METADATA").is_file():
            raise RuntimeError(f"桌面后端的包信息缺少 METADATA: {info.name}")
        distribution = metadata.Distribution.at(info)
        name = normalized_name(distribution.metadata["Name"])
        supplied_license(name, distribution.version)  # Fails when the kept text is of another version.
        if any(
            path.is_file() and path.stat().st_size and is_license_text(path.relative_to(info).as_posix())
            for path in info.rglob("*")
        ):
            versions.setdefault(name, set()).add(distribution.version)
        else:
            missing.add(f"{name} {distribution.version}")
    if missing:
        raise RuntimeError(f"桌面后端里这些包没有许可证全文: {', '.join(sorted(missing))}")

    listed = _NOTICE_ROW.findall(notices.read_text(encoding="utf-8"))
    if not listed:
        raise RuntimeError(f"没有在 {notices.name} 里读到依赖表")
    problems = [
        f"{name} 应为 {version}，产物里是 {', '.join(sorted(versions.get(normalized_name(name), ()))) or '没有许可证全文'}"
        for name, version in listed
        if versions.get(normalized_name(name)) != {version}
    ]
    if problems:
        raise RuntimeError(f"桌面后端与 {notices.name} 的依赖表不一致: {'; '.join(problems)}")


def verify_backend(repo_root: Path, expected_flavor: str | None = None) -> Path:
    verify_defaults(repo_root / "desktop" / "generated" / "default-config")
    executable_name = "determinflow-backend.exe" if sys.platform == "win32" else "determinflow-backend"
    backend = repo_root / "desktop" / "runtime" / "backend" / executable_name
    if not backend.is_file():
        raise RuntimeError(f"桌面后端不存在: {backend}")
    verify_claude_agent_sdk_files(backend.parent)
    verify_claude_agent_sdk_modules(backend)
    verify_image_support(backend)
    verify_python_license(backend.parent)
    verify_lgpl_pyte_files(backend.parent)
    verify_license_texts(backend.parent, repo_root / "THIRD_PARTY_NOTICES.md")

    if expected_flavor:
        runtime_snapshot = backend.parent / "_internal" / "bundled-plugins"
        if expected_flavor == "full":
            verify_bundled_plugins(runtime_snapshot)
        elif runtime_snapshot.exists():
            raise RuntimeError("桌面 Core 后端意外包含 Full Plugin 快照")
    return backend


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-flavor", choices=("core", "full"))
    options = parser.parse_args()
    verify_backend(Path(__file__).resolve().parents[2], options.expected_flavor)
    LOGGER.info("桌面运行时边界验证通过")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
