from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _read(relative_path: str) -> str:
    return (REPO_ROOT / relative_path).read_text(encoding="utf-8")


def test_direct_dependency_inputs_are_exactly_pinned() -> None:
    requirement_files = [
        "requirements.txt",
        "requirements-dev.txt",
    ]
    for requirement_file in requirement_files:
        for line in _read(requirement_file).splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "-r ")):
                continue
            assert "==" in stripped, f"{requirement_file} 存在未锁定依赖: {stripped}"
