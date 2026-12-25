"""Install desktop build dependencies from macOS 11 wheels for the processor of this Mac."""

from __future__ import annotations

import logging
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

LOGGER = logging.getLogger("desktop.install_macos_build_dependencies")
MACOS_WHEEL_PLATFORMS = {"arm64": "macosx_11_0_arm64", "x86_64": "macosx_11_0_x86_64"}
# cryptography 49 and later have no wheels for Intel Macs. The backend only checks Ed25519 signatures with it.
INTEL_VERSIONS = {"cryptography": "48.0.1"}
# The backend carries the Python part of this package for the cli-agents plugin.
CLAUDE_AGENT_SDK = "claude-agent-sdk==0.2.179"
# Parts of these two end up in the backend, so THIRD_PARTY_NOTICES.md names the same versions.
PACKAGING_TOOLS = ("pyinstaller==6.21.0", "pyinstaller-hooks-contrib==2026.11")
BUILD_TOOLS = (*PACKAGING_TOOLS, "pytest==9.1.1", CLAUDE_AGENT_SDK)


def macos_requirements(locked: str, machine: str) -> str:
    """The locked requirements, with the versions an Intel Mac needs instead."""
    if machine != "x86_64":
        return locked
    for name, version in INTEL_VERSIONS.items():
        locked, count = re.subn(rf"(?m)^{re.escape(name)}==[^\s;]+", f"{name}=={version}", locked)
        if count != 1:
            raise RuntimeError(f"运行依赖锁里应有且只有一行 {name}，实际 {count} 行")
    return locked


def build_macos_dependency_commands(
    requirements: Path,
    wheelhouse: Path,
    *,
    machine: str,
    python_executable: Path,
    python_version: str,
) -> tuple[list[str], list[str]]:
    packages = ["-r", str(requirements), *BUILD_TOOLS]
    pip = [str(python_executable), "-m", "pip"]
    download = [
        *pip,
        "download",
        "--platform",
        MACOS_WHEEL_PLATFORMS[machine],
        "--python-version",
        python_version,
        "--only-binary=:all:",
        "--dest",
        str(wheelhouse),
        *packages,
    ]
    install = [
        *pip,
        "install",
        "--no-index",
        "--find-links",
        str(wheelhouse),
        *packages,
    ]
    return download, install


def install_macos_build_dependencies(repo_root: Path) -> None:
    machine = platform.machine()
    if sys.platform != "darwin" or machine not in MACOS_WHEEL_PLATFORMS:
        raise RuntimeError("macOS 桌面依赖只能在 macOS 上安装")
    lock = repo_root / "requirements.lock"
    if not lock.is_file():
        raise RuntimeError(f"缺少运行依赖锁: {lock}")

    python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    with tempfile.TemporaryDirectory(prefix="determinflow-macos11-wheels-") as raw_dir:
        wheelhouse = Path(raw_dir)
        requirements = wheelhouse / "requirements.txt"
        requirements.write_text(macos_requirements(lock.read_text(encoding="utf-8"), machine), encoding="utf-8")
        download, install = build_macos_dependency_commands(
            requirements,
            wheelhouse,
            machine=machine,
            python_executable=Path(sys.executable),
            python_version=python_version,
        )
        subprocess.run(download, check=True)
        subprocess.run(install, check=True)
    LOGGER.info("macOS 11 %s 桌面构建依赖安装完成", machine)


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    install_macos_build_dependencies(repo_root)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
