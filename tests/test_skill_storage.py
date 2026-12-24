from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.core import default_resources
from src.core.default_resources import provision_core_skills
from src.skills.storage import (
    CORE_RESOURCE_MARKER,
    SkillStorageLayout,
    migrate_legacy_skill_layout,
)


def _write_skill(root: Path, skill_id: str, content: str) -> Path:
    skill_file = root / skill_id / "SKILL.md"
    skill_file.parent.mkdir(parents=True, exist_ok=True)
    skill_file.write_text(content, encoding="utf-8")
    return skill_file


def test_migration_separates_flat_skills_by_lifecycle(tmp_path: Path) -> None:
    bundled = tmp_path / "bundled"
    skills_root = tmp_path / "data" / "skills"
    core_content = "---\nname: core-guide\ndescription: Core\n---\n"
    _write_skill(bundled, "core-guide", core_content)
    _write_skill(skills_root, "core-guide", core_content)
    _write_skill(skills_root, "local-guide", "local")
    _write_skill(skills_root, "market-guide", "market")
    (skills_root / CORE_RESOURCE_MARKER).write_text("{}", encoding="utf-8")
    provenance = skills_root.parent / "resource-provenance.json"
    provenance.write_text(
        json.dumps({
            "schema_version": 1,
            "resources": {
                "skill:market-guide": {
                    "resource_type": "skill",
                    "local_id": "market-guide",
                    "source": {"kind": "marketplace"},
                    "package": {},
                    "installed_at": None,
                }
            },
        }),
        encoding="utf-8",
    )

    layout = SkillStorageLayout.from_root(skills_root)
    report = migrate_legacy_skill_layout(layout, bundled_skills=bundled)

    assert report.moved_builtin == ("core-guide",)
    assert report.moved_local == ("local-guide",)
    assert report.moved_marketplace == ("market-guide",)
    assert report.backed_up == ()
    assert (layout.builtin / "core-guide" / "SKILL.md").is_file()
    assert (layout.local / "local-guide" / "SKILL.md").is_file()
    assert (layout.marketplace / "market-guide" / "SKILL.md").is_file()
    assert report.backup_directory is not None
    assert (report.backup_directory / CORE_RESOURCE_MARKER).is_file()


def test_migration_backs_up_divergent_core_before_provisioning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults = tmp_path / "defaults"
    bundled = defaults / "skills"
    skills_root = tmp_path / "data" / "skills"
    _write_skill(bundled, "workflow-guide", "current bundled content")
    _write_skill(skills_root, "workflow-guide", "legacy customized content")
    monkeypatch.setattr(default_resources, "DEFAULT_RESOURCES_DIR", defaults)

    layout = SkillStorageLayout.from_root(skills_root)
    report = migrate_legacy_skill_layout(layout, bundled_skills=bundled)
    provision_core_skills(layout.builtin)

    assert report.backed_up == ("workflow-guide",)
    assert report.backup_directory is not None
    assert (
        report.backup_directory / "workflow-guide" / "SKILL.md"
    ).read_text(encoding="utf-8") == "legacy customized content"
    assert (layout.builtin / "workflow-guide" / "SKILL.md").read_text(
        encoding="utf-8"
    ) == "current bundled content"


def test_migration_fails_closed_when_target_already_exists(tmp_path: Path) -> None:
    bundled = tmp_path / "bundled"
    skills_root = tmp_path / "data" / "skills"
    _write_skill(skills_root, "local-guide", "legacy")
    layout = SkillStorageLayout.from_root(skills_root)
    _write_skill(layout.local, "local-guide", "existing")

    with pytest.raises(FileExistsError, match="避免覆盖"):
        migrate_legacy_skill_layout(layout, bundled_skills=bundled)

    assert (skills_root / "local-guide" / "SKILL.md").read_text(
        encoding="utf-8"
    ) == "legacy"
    assert (layout.local / "local-guide" / "SKILL.md").read_text(
        encoding="utf-8"
    ) == "existing"


# --- Merged from test_core_skill_catalog.py ---
import json
import re
from pathlib import Path

import yaml

from src.core.default_resources import DEFAULT_RESOURCES_DIR, provision_core_skills
from src.skills.loader import SkillLoader
from src.skills.validation import security_scan, validate_frontmatter


REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_SKILLS_DIR = DEFAULT_RESOURCES_DIR / "skills"
CORE_SKILL_IDS = {
    "agent-definition-guide",
    "automation-guide",
    "prompt-template-guide",
    "script-library-guide",
    "skill-rule-authoring-guide",
    "workflow-guide",
}
RETIRED_SKILL_IDS = {
    "agent-config-guide",
    "coder-workflow",
    "effective-research",
    "explore-oss-project",
    "hello-world-demo",
    "python-best-practices",
    "rule-creator",
    "script-library-manager",
    "skill-creator",
    "storage-decision-rules",
}


def _frontmatter(skill_file: Path) -> dict:
    content = skill_file.read_text(encoding="utf-8")
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n", content, re.DOTALL)
    assert match is not None, f"missing frontmatter: {skill_file}"
    parsed = yaml.safe_load(match.group(1))
    assert isinstance(parsed, dict)
    return parsed


def test_versioned_core_skill_catalog_is_exact_release_whitelist() -> None:
    actual = {
        path.name
        for path in CORE_SKILLS_DIR.iterdir()
        if path.is_dir() and (path / "SKILL.md").is_file()
    }

    assert actual == CORE_SKILL_IDS


def test_versioned_core_skills_are_valid_focused_and_safe() -> None:
    for skill_id in sorted(CORE_SKILL_IDS):
        skill_file = CORE_SKILLS_DIR / skill_id / "SKILL.md"
        content = skill_file.read_text(encoding="utf-8")
        frontmatter = _frontmatter(skill_file)

        assert frontmatter["name"] == skill_id
        assert "必须" in frontmatter["description"]
        assert len(content.splitlines()) < 500
        assert validate_frontmatter(content) == (True, "")
        assert security_scan(content) == (True, "")


def test_fresh_runtime_provision_loads_exact_core_catalog(tmp_path: Path) -> None:
    runtime_skills = tmp_path / "skills"

    provision_core_skills(runtime_skills)
    loaded = SkillLoader(runtime_skills).load_all()

    assert {skill.id for skill in loaded} == CORE_SKILL_IDS


def test_skills_config_matches_versioned_core_catalog() -> None:
    config = json.loads(
        (REPO_ROOT / "config" / "skills_config.json").read_text(encoding="utf-8")
    )

    assert set(config["skill_configs"]) == CORE_SKILL_IDS
    assert set(config["skills"]) == CORE_SKILL_IDS
    for skill_id in CORE_SKILL_IDS:
        assert config["skill_configs"][skill_id] == {
            "enabled": True,
            "priority": 50,
            "auto_inject": True,
        }
        assert config["skills"][skill_id] == {
            "group_ids": ["default"],
        }


def test_prompt_config_references_only_current_authoring_skill() -> None:
    prompt_text = (REPO_ROOT / "config" / "prompts_config.json").read_text(
        encoding="utf-8"
    )

    assert "skill-rule-authoring-guide" in prompt_text
    for retired_skill_id in RETIRED_SKILL_IDS:
        assert retired_skill_id not in prompt_text
