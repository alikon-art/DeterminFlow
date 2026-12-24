"""Conservative file classification; pytest still collects every test by default."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
LAYERS = {"fast", "integration", "e2e"}

# This is a reviewed lower bound, never the complete storage selection rule.
REVIEWED_STORAGE = frozenset(json.loads(
    Path(__file__).with_name("storage-reviewed-files.json").read_text()
))
MATRIX_REVIEW = json.loads(Path(__file__).with_name("mode-matrix-review.json").read_text())
REVIEWED_ONCE = {entry["path"]: entry for entry in MATRIX_REVIEW["once"]}
REVIEWED_MATRIX = {entry["path"]: entry["reason"] for entry in MATRIX_REVIEW["matrix"]}
FAST_FILES = frozenset({
    "test_extension_manifest.py", "test_extension_resource_ids.py",
    "test_provider_errors.py", "test_tool_error_details.py",
    "test_tool_provider_schema.py", "test_workflow_failure_policy.py",
    "test_workflow_http_policy.py", "test_workflow_tool_policy.py",
    "test_workflow_variable_resolution.py", "test_test_suite_policy.py",
    "test_test_suite_cache.py",
})
STORAGE_MODULES = (
    "src.agent.session", "src.agent.checkpoint", "src.workflow",
    "src.web.ws_handlers", "src.web.routes.sessions",
    "src.web.session", "src.extension.sessions",
)
STORAGE_WORDS = re.compile(r"checkpoint|session|workflow|conversation", re.I)
STORAGE_MARKER = re.compile(r"\b(?:pytest\.)?mark\.storage\b")
MATRIX_MARKER = re.compile(r"\b(?:pytest\.)?mark\.mode_matrix\b")
PROCESS_WORDS = re.compile(r"subprocess\.|Popen\(|create_subprocess|multiprocessing\.")


@dataclass(frozen=True)
class FilePolicy:
    layer: str
    storage: bool
    serial: bool
    release: bool
    storage_reason: str
    mode_matrix: bool = True
    matrix_reason: str = "unreviewed storage dependency"
    reviewed_once: bool = False


def _module_name(path: Path, root: Path) -> str:
    parts = path.relative_to(root).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


@lru_cache(maxsize=None)
def imported_modules(path: Path, root: Path) -> tuple[str, ...]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    package = _module_name(path, root).split(".")
    if path.name != "__init__.py":
        package.pop()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            prefix = package[:len(package) - node.level + 1] if node.level else []
            module = ".".join([*prefix, *([node.module] if node.module else [])])
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)
    return tuple(sorted(names))


def _module_path(name: str, root: Path) -> Path | None:
    base = root.joinpath(*name.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


@lru_cache(maxsize=None)
def storage_dependency(path: Path, root: Path = ROOT) -> bool:
    """Follow local imports, including test helpers and relative source imports.

    The traversal is deliberately broad: unknown/unreadable local dependencies
    are included. A new related test does not need to be added to the JSON file.
    """
    pending, visited = [path], set()
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        try:
            modules = imported_modules(current, root)
        except (OSError, SyntaxError, UnicodeError):
            return True
        for name in modules:
            if name.startswith(STORAGE_MODULES):
                return True
            dependency = _module_path(name, root)
            if dependency is not None:
                pending.append(dependency)
    return False


@lru_cache(maxsize=None)
def classify_file(path: Path, root: Path = ROOT) -> FilePolicy:
    path, root = path.resolve(), root.resolve()
    relative = path.relative_to(root).as_posix()
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return FilePolicy("integration", True, True, False, "unreadable")
    reason = (
        "reviewed" if relative in REVIEWED_STORAGE else
        "explicit storage marker" if STORAGE_MARKER.search(source) or MATRIX_MARKER.search(source) else
        "storage/session/workflow text" if STORAGE_WORDS.search(source + path.name) else
        "local import dependency" if storage_dependency(path, root) else ""
    )
    # This is a small semantic audit, not an inferred dependency exemption.
    # Only the reviewed test text may avoid the outer checkpoint-mode matrix;
    # new/changed tests retain the conservative storage selection above.
    review = REVIEWED_ONCE.get(relative)
    reviewed_once = bool(review and hashlib.sha256(source.encode()).hexdigest() == review["sha256"])
    if reviewed_once:
        try:
            ast.parse(source)
        except SyntaxError:
            reviewed_once = False
    mode_matrix = bool(MATRIX_MARKER.search(source)) or (bool(reason) and not reviewed_once)
    matrix_reason = (
        f"reviewed once: {review['reason']}" if reviewed_once else
        f"review changed; conservative matrix: {reason}" if review else
        REVIEWED_MATRIX.get(relative, reason)
    )
    release = path.name.startswith(("test_production_", "test_release_")) or any(
        token in path.name for token in ("joint_activation", "prepare_release", "recovery_point")
    )
    # Real process tests form the slow layer; unknown new files remain integration.
    layer = "fast" if path.name in FAST_FILES else (
        "e2e" if PROCESS_WORDS.search(source) else "integration"
    )
    # These suites can exercise a shared local Docker daemon/image. Do not run
    # them concurrently with other workers; ordinary subprocess tests are safe.
    serial = "PRODUCTION_NGINX_TEST_IMAGE" in source
    return FilePolicy(layer, bool(reason), serial, release, reason,
                      mode_matrix, matrix_reason, reviewed_once)


def selected_nodes(items: list[dict], selection: str) -> list[dict]:
    if selection == "mode_matrix":
        return [item for item in items if "mode_matrix" in item["markers"]]
    if selection == "storage":
        return [item for item in items if "storage" in item["markers"]]
    if selection == "fast":
        return [item for item in items if "fast" in item["markers"]]
    return list(items)


def phase_plan(stage: str, configuration: str = "off") -> list[dict[str, str]]:
    if stage == "merge":
        return [{"configuration": "off", "selection": "all"},
                {"configuration": "sqlite", "selection": "mode_matrix"}]
    if stage == "release":
        return [{"configuration": value, "selection": "all"}
                for value in ("off", "sqlite")]
    return [{"configuration": configuration,
             "selection": "fast" if stage == "fast" else "all"}]
