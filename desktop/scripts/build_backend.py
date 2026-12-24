"""Build the PyInstaller onedir backend used by the desktop application."""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from desktop.scripts.install_macos_build_dependencies import CLAUDE_AGENT_SDK
from desktop.scripts.stage_defaults import stage_defaults
from src.database.connect import sqlite_wal_reset_fix_present

LOGGER = logging.getLogger("desktop.build_backend")
BUILD_PYTHON = "3.11.16"
TocEntry = tuple[str, str, str]
SUPPLIED_LICENSES = Path(__file__).resolve().parents[1] / "pyinstaller" / "licenses"
PYTHON_THIRD_PARTY_LICENSES = SUPPLIED_LICENSES / "python" / "THIRD_PARTY_LICENSES.txt"
_LICENSE_NAME = re.compile(r"licen[cs]e|copying", re.IGNORECASE)
_NOTICE_NAME = re.compile(r"notice|authors|copyright", re.IGNORECASE)


def is_license_text(path: str) -> bool:
    """Whether a path relative to a ``.dist-info`` directory is a license text."""
    parts = path.split("/")
    if _NOTICE_NAME.match(parts[-1]):
        return False
    return parts[0] == "licenses" or (len(parts) == 1 and bool(_LICENSE_NAME.match(parts[0])))


def _is_kept_metadata(path: str) -> bool:
    return path == "METADATA" or path.startswith("licenses/") or is_license_text(path) or (
        "/" not in path and bool(_NOTICE_NAME.match(path))
    )


def normalized_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def python_license_file() -> Path:
    """The license that comes with the Python the backend is built with."""
    # Unix keeps it in the standard library, Windows next to python.exe.
    for directory in (sysconfig.get_path("stdlib"), sys.base_prefix):
        path = Path(directory) / "LICENSE.txt"
        if path.is_file():
            return path
    raise RuntimeError(f"打包用的 Python 没有附带 LICENSE.txt: {sys.base_prefix}")


def python_third_party_licenses_file(path: Path = PYTHON_THIRD_PARTY_LICENSES) -> Path:
    """The license texts of third-party C libraries linked into or shipped with the build Python."""
    if path.is_file():
        return path
    raise RuntimeError(f"缺少 Python 静态链接第三方库的许可证全文: {path}")


def supplied_license(name: str, version: str, directory: Path = SUPPLIED_LICENSES) -> Path | None:
    """The license text kept in this repository for a distribution published without it."""
    record = json.loads((directory / "sources.json").read_text(encoding="utf-8")).get(normalized_name(name))
    if record is None:
        return None
    if record["version"] != version:
        raise RuntimeError(
            f"{name} 的版本是 {version}，仓库里保存的许可证全文取自 {record['version']}。"
            f"请从 {version} 的上游源码重新取 LICENSE，并更新 {directory.name}/sources.json"
        )
    filename = record.get("file", "LICENSE")
    return directory / normalized_name(name) / filename


def _real_path(path: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.realpath(path))


def with_distribution_licenses(
    collected: list[TocEntry],
    datas: list[TocEntry],
    roots: list[str] | None = None,
) -> list[TocEntry]:
    """Add the metadata and license texts of the distributions the collected files belong to.

    ``collected`` and ``datas`` are PyInstaller entries of (name, source, type). The owner of a file
    comes from the RECORD of the installed distributions, including those that a distribution such as
    setuptools vendors. Metadata of a distribution without any collected file is dropped.
    """
    if roots is None:
        roots = [path for path in sys.path if next(Path(path or ".").glob("*.dist-info"), None)]
    owners: dict[str, Path] = {}
    info_files: dict[Path, list[tuple[str, str, str]]] = {}
    for root in map(Path, roots):
        # Outer distributions first: the more specific vendored one takes over its files.
        for info in sorted(root.rglob("*.dist-info"), key=lambda path: len(path.parts)):
            destination = info.relative_to(root).as_posix()
            if info in info_files or not (info / "RECORD").is_file():
                continue
            info_files[info] = [
                (path.relative_to(info).as_posix(), f"{destination}/{path.relative_to(info).as_posix()}", str(path))
                for path in sorted(info.rglob("*"))
                if path.is_file()
            ]
            for file in metadata.Distribution.at(info).files or []:
                owners[_real_path(file.locate())] = info
    info_sources = {_real_path(source): info for info, files in info_files.items() for _, _, source in files}

    bundled: set[Path] = set()
    prefixes = tuple(_real_path(root) + os.sep for root in roots)
    for name, source, _kind in [*collected, *datas]:
        path = _real_path(source)
        if path in info_sources:
            continue
        if path in owners:
            bundled.add(owners[path])
        elif path.startswith(prefixes):
            raise RuntimeError(f"不知道打包的文件属于哪个 Python 包，无法带上许可证: {name} ({source})")

    kept = [entry for entry in datas if info_sources.get(_real_path(entry[1])) in {None, *bundled}]
    present = {name.replace(os.sep, "/") for name, _source, _kind in kept}
    for info in sorted(bundled):
        kept += [
            (os.path.normpath(target), source, "DATA")
            for relative, target, source in info_files[info]
            if _is_kept_metadata(relative) and target not in present
        ]
        distribution = metadata.Distribution.at(info)
        supplied = supplied_license(distribution.metadata["Name"], distribution.version)
        if supplied:
            destination = next(target for relative, target, _source in info_files[info] if relative == "METADATA")
            kept.append((os.path.normpath(f"{Path(destination).parent}/licenses/{supplied.name}"), str(supplied), "DATA"))
    return kept


def check_build_python(sqlite_version: str | None = None) -> None:
    """Refuse a Python whose SQLite the packaged backend would refuse at startup."""
    version = sqlite_version or sqlite3.sqlite_version
    if sqlite_wal_reset_fix_present(version):
        return
    raise RuntimeError(
        f"不能用这个 Python 打包: {sys.executable}（Python {platform.python_version()}，SQLite {version}）。"
        "它自带的 SQLite 不满足后端的版本要求，打出的后端打不开数据库。"
        f"请改用 uv 安装的 Python {BUILD_PYTHON}，步骤见 desktop/README.md 的“构建后端”。"
    )


def check_claude_agent_sdk() -> None:
    """Require the pinned package that the cli-agents plugin needs inside the backend."""
    name, expected = CLAUDE_AGENT_SDK.split("==")
    try:
        installed = metadata.version(name)
    except metadata.PackageNotFoundError:
        installed = "未安装"
    if installed != expected:
        raise RuntimeError(f"打包环境的 {name} 应为 {expected}，实际为 {installed}")


def check_plugin_requirements(snapshot_dir: Path) -> None:
    """Require every bundled plugin dependency: a packaged backend cannot install any later."""
    from src.plugin_system.dependencies import _requirements_are_satisfied

    for requirements in sorted(snapshot_dir.glob("checkouts/*/*/requirements.txt")):
        if not _requirements_are_satisfied(requirements):
            wanted = ", ".join(requirements.read_text(encoding="utf-8").split())
            raise RuntimeError(f"打包环境的依赖版本与插件 {requirements.parts[-3]} 的要求不一致: {wanted}")


def build_backend(
    repo_root: Path,
    *,
    flavor: str = "core",
    plugin_repository: Path | None = None,
) -> Path:
    check_build_python()
    check_claude_agent_sdk()
    desktop_root = repo_root / "desktop"
    runtime_root = desktop_root / "runtime"
    backend_dir = runtime_root / "backend"
    work_dir = desktop_root / ".build" / "pyinstaller"
    generated = desktop_root / "generated" / "default-config"
    bundled_plugins = desktop_root / "generated" / "bundled-plugins"

    stage_defaults(repo_root, generated)
    if flavor == "full":
        # Imported here so that the checks above also run on a Python without the dependencies.
        from desktop.scripts.stage_official_plugins import stage_official_plugins

        stage_official_plugins(repo_root, bundled_plugins, repository=plugin_repository)
        check_plugin_requirements(bundled_plugins)
    else:
        shutil.rmtree(bundled_plugins, ignore_errors=True)
    shutil.rmtree(backend_dir, ignore_errors=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--distpath",
            str(runtime_root),
            "--workpath",
            str(work_dir),
            str(desktop_root / "pyinstaller" / "determinflow-backend.spec"),
        ],
        cwd=repo_root,
        check=True,
    )

    executable_name = (
        "determinflow-backend.exe" if sys.platform == "win32" else "determinflow-backend"
    )
    executable = backend_dir / executable_name
    if not executable.is_file():
        raise RuntimeError(f"PyInstaller 后端未生成: {executable}")

    python_alias = backend_dir / ("python.exe" if sys.platform == "win32" else "python")
    shutil.copy2(executable, python_alias)
    LOGGER.info("桌面后端已生成: %s", backend_dir)
    return backend_dir


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--flavor", choices=("core", "full"), default="core")
    parser.add_argument(
        "--plugin-repository",
        type=Path,
        help="Take the locked plugin commit from this local Git repository instead of the official one.",
    )
    options = parser.parse_args()
    if options.plugin_repository and options.flavor != "full":
        parser.error("--plugin-repository 只用于 --flavor full")
    repo_root = Path(__file__).resolve().parents[2]
    build_backend(repo_root, flavor=options.flavor, plugin_repository=options.plugin_repository)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
