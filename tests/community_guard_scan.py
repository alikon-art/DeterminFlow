"""守护检查共用的源码读取：导出范围内的 Python 源码，按仓库相对路径取文本。"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCANNED = ("src/", "desktop/python/", "scripts/")


def python_sources(root: Path) -> dict[str, str]:
    """Exported Python sources. The repository also holds scripts that are never exported."""
    include = root / "community/export/include.txt"
    if include.is_file():
        names = [line.strip() for line in include.read_text(encoding="utf-8").splitlines()]
        # A new source file is scanned before anyone adds it to the list.
        names += [path.relative_to(root).as_posix() for path in (root / "src").rglob("*.py")]
    else:
        names = [path.relative_to(root).as_posix() for prefix in SCANNED for path in (root / prefix).rglob("*.py")]
        names.append("run.py")
    return {
        name: (root / name).read_text(encoding="utf-8")
        for name in sorted(set(names))
        if name.endswith(".py") and (name == "run.py" or name.startswith(SCANNED)) and (root / name).is_file()
    }


@lru_cache(maxsize=None)
def real_sources() -> dict[str, str]:
    sources = python_sources(ROOT)
    assert {"run.py", "src/web_server.py", "desktop/python/entrypoint.py", "scripts/database_setup.py"} <= set(sources)
    return sources


@lru_cache(maxsize=None)
def parse(source: str) -> ast.Module:
    return ast.parse(source)


def walk_functions(tree: ast.AST, owner: str = "<module>") -> Iterator[tuple[str, ast.AST]]:
    """Yield every node with the name of the innermost function around it."""
    for child in ast.iter_child_nodes(tree):
        yield owner, child
        inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else owner
        yield from walk_functions(child, inner)


def imported_modules(path: str, node: ast.AST) -> list[str]:
    """Absolute dotted names an import statement may load, with relative imports resolved."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if not isinstance(node, ast.ImportFrom):
        return []
    base = node.module or ""
    if node.level:
        package = path.split("/")[:-1]
        parents = package[:len(package) - node.level + 1]
        base = ".".join([*parents, base] if base else parents)
    return [base, *(f"{base}.{alias.name}" for alias in node.names)]
