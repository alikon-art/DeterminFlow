# -*- mode: python ; coding: utf-8 -*-

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules, copy_metadata


project_root = Path(SPECPATH).parents[1]
sys.path.insert(0, str(project_root))
from desktop.scripts.build_backend import (
    python_license_file,
    python_third_party_licenses_file,
    with_distribution_licenses,
)

generated_config = project_root / "desktop" / "generated" / "default-config"
core_defaults = project_root / "src" / "core" / "defaults"
core_tokenizers = project_root / "src" / "core" / "tokenizers"
bundled_plugins = project_root / "desktop" / "generated" / "bundled-plugins"

for required_path in (generated_config, core_defaults, core_tokenizers):
    if not required_path.exists():
        raise RuntimeError(f"Desktop build input is missing: {required_path}")

datas = [
    (str(generated_config), "config"),
    (str(core_defaults), "src/core/defaults"),
    (str(core_tokenizers), "src/core/tokenizers"),
    (str(python_license_file()), "licenses/python"),
    (str(python_third_party_licenses_file()), "licenses/python"),
]
if bundled_plugins.is_dir():
    datas.append((str(bundled_plugins), "bundled-plugins"))
for distribution in (
    "anthropic",
    "claude-agent-sdk",
    "fastapi",
    "httpx",
    "langchain-anthropic",
    "langchain-core",
    "langchain-openai",
    "langgraph",
    "mcp",
    "openai",
    "uvicorn",
):
    datas += copy_metadata(distribution)

# The entry point runs the CLI tool bridge from this module; its own needs are httpx and mcp.
hiddenimports = ["httpx", "src.cli_agent.bridge_server"]
hiddenimports += collect_submodules("anthropic")
# Only the modules: the Claude Code program inside this package is proprietary and never shipped.
hiddenimports += collect_submodules("claude_agent_sdk")
hiddenimports += collect_submodules("langchain_anthropic")
hiddenimports += collect_submodules("langchain_core")
hiddenimports += collect_submodules(
    "langchain_openai",
    filter=lambda name: not name.startswith("langchain_openai.middleware"),
)
hiddenimports += collect_submodules("langgraph")
hiddenimports += collect_submodules(
    "mcp",
    filter=lambda name: not name.startswith("mcp.cli"),
)
hiddenimports += collect_submodules("uvicorn")
hiddenimports += collect_submodules("watchdog.observers")

a = Analysis(
    [str(project_root / "desktop" / "python" / "entrypoint.py")],
    pathex=[str(project_root)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "tkinter", "uvloop"],
    noarchive=False,
    module_collection_mode={"pyte": "py"},
    optimize=1,
)
# Carry the metadata and license texts of every distribution that ended up in the backend.
a.datas = with_distribution_licenses([*a.scripts, *a.pure, *a.binaries], a.datas)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="determinflow-backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="backend",
)
