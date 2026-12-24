"""
Skill 管理器 - 支持渐进式披露（Progressive Disclosure）

根据 Agent Skills 标准，skills 分三个阶段加载：
1. Discovery（发现）：启动时只加载 name 和 description（~100 tokens）
2. Activation（激活）：任务匹配时读取完整 SKILL.md（< 5000 tokens）
3. Execution（执行）：按需加载 scripts/references/assets 文件
"""
import hashlib
import json
import logging
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.extension_api.registrar import OwnedPath
from src.resources.policy import ResourceReadOnlyError
from src.resources import ResourceProvenanceStore

from .models import Skill, SkillCategory
from .loader import SkillLoader
from .file_watcher import SkillRuleWatcher
from .storage import BUILTIN_SKILL_OWNER, MARKETPLACE_SKILL_OWNER

logger = logging.getLogger(__name__)

_SKILL_RESOURCE_SUBDIRS = ("scripts", "references", "assets")


def _resolve_contained_regular_file(root: Path, file_path: str) -> Path | None:
    """Resolve a relative regular file without leaving the authorized Skill directory."""
    if not isinstance(file_path, str) or not file_path or "\x00" in file_path:
        return None
    relative = Path(file_path)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    try:
        resolved_root = root.resolve()
        resolved = (resolved_root / relative).resolve()
        if resolved.is_relative_to(resolved_root) and resolved.is_file():
            return resolved
    except (OSError, RuntimeError):
        return None
    return None


def _list_contained_resource_paths(root: Path) -> list[str]:
    """List supported resource directories, excluding files that resolve outside the Skill."""
    resources: list[str] = []
    for subdir in _SKILL_RESOURCE_SUBDIRS:
        start = root / subdir
        if start.is_symlink() or not start.is_dir():
            continue
        for path in start.rglob("*"):
            relative = str(path.relative_to(root))
            if _resolve_contained_regular_file(root, relative) is not None:
                resources.append(relative)
    return sorted(resources)


class SkillManager:
    """
    Skill 管理器 - 实现渐进式披露
    
    负责：
    - 加载和缓存所有 skills
    - 根据 agent 类型筛选适用的 skills
    - 生成注入到 prompt 的 skill 内容（支持不同披露级别）
    - 提供 CRUD 接口
    """

    def __init__(
        self,
        skills_dir: Path,
        config_manager: "SkillConfigManager | None" = None,
        rules_dir: Path | None = None,
        rule_manager: "RuleManager | None" = None,
        *,
        builtin_skills_dir: Path | None = None,
        marketplace_skills_dir: Path | None = None,
        provenance_path: Path | None = None,
        resource_roots: list[OwnedPath] | None = None,
        owner_enabled: Callable[[str], bool] | None = None,
    ):
        skills_dir = skills_dir.resolve()
        self.skills_dir = skills_dir
        self.local_skills_dir = skills_dir
        self.builtin_skills_dir = (
            builtin_skills_dir.resolve() if builtin_skills_dir is not None else None
        )
        self.marketplace_skills_dir = (
            marketplace_skills_dir.resolve()
            if marketplace_skills_dir is not None
            else skills_dir
        )
        self.uses_source_owned_roots = (
            self.builtin_skills_dir is not None
            or self.marketplace_skills_dir != skills_dir
        )
        managed_roots: list[OwnedPath] = []
        if self.builtin_skills_dir is not None:
            self.builtin_skills_dir.mkdir(parents=True, exist_ok=True)
            managed_roots.append(
                OwnedPath(BUILTIN_SKILL_OWNER, self.builtin_skills_dir)
            )
        if self.marketplace_skills_dir != skills_dir:
            self.marketplace_skills_dir.mkdir(parents=True, exist_ok=True)
            managed_roots.append(
                OwnedPath(MARKETPLACE_SKILL_OWNER, self.marketplace_skills_dir)
            )

        def root_enabled(owner: str) -> bool:
            if owner in {BUILTIN_SKILL_OWNER, MARKETPLACE_SKILL_OWNER}:
                return True
            return owner_enabled(owner) if owner_enabled is not None else True

        self.loader = SkillLoader(
            skills_dir,
            resource_roots=[*managed_roots, *(resource_roots or [])],
            owner_enabled=root_enabled,
        )
        self.config_manager = config_manager
        self.provenance_store = ResourceProvenanceStore(
            provenance_path or skills_dir.parent / "resource-provenance.json"
        )
        self._skills: dict[str, Skill] = {}
        self._skills_lock = threading.Lock()
        self._load_all_skills()
        
        # 文件监控器
        self._file_watcher: SkillRuleWatcher | None = None
        self._rules_dir = rules_dir
        self._rule_manager = rule_manager

    def _load_all_skills(self):
        """加载所有 skills 到内存。

        在锁内完成新字典的构建和引用替换，防止文件监控线程
        与主线程并发读写 _skills 导致不一致。
        """
        skills = self.loader.load_all()
        new_skills = {skill.id: skill for skill in skills}
        logger.info(f"SkillManager 已加载 {len(new_skills)} 个 skills")
        
        self.resource_owners = {
            skill.id: skill.metadata["resource_owner"] for skill in skills
            if skill.metadata.get("resource_read_only") and skill.metadata.get("resource_owner")
            and skill.metadata["resource_owner"] not in {BUILTIN_SKILL_OWNER, MARKETPLACE_SKILL_OWNER}
        }

        # 同步配置文件
        if self.config_manager:
            self.config_manager.resource_owners = self.resource_owners
            skill_ids = list(new_skills.keys())
            self.config_manager.sync_with_directory(
                skill_ids,
                defaults={
                    skill.id: {
                        "priority": skill.priority,
                        "agent_types": skill.agent_types,
                    }
                    for skill in skills
                },
            )
            # 从配置恢复本地运行设置（不回写 SKILL.md）。
            for skill_id, skill in new_skills.items():
                skill.enabled = self.config_manager.get_enabled(skill_id)
                configured_priority = self.config_manager.get_priority(skill_id)
                if configured_priority is not None:
                    skill.priority = configured_priority
                if skill_id not in self.config_manager.resource_owners or any(
                    "agent_types" in config for config in (
                        self.config_manager.get_config(skill_id),
                        self.config_manager.get_skill_configs().get(skill_id, {}),
                    )
                ):
                    skill.agent_types = self.config_manager.get_agent_types(skill_id)
                scope_override = self.config_manager.get_scope_override(skill_id)
                effective_scope = scope_override or skill.scope
                skill.workflow_only = effective_scope == "workflow"

        for skill in new_skills.values():
            self._attach_provenance(skill)

        with self._skills_lock:
            self._skills = new_skills

    def reload(self):
        """重新加载所有 skills（用于运行时刷新）"""
        # 先重新加载配置管理器（获取最新配置），再加载技能（依赖配置恢复 enabled 状态）
        if self.config_manager:
            self.config_manager.reload()

        self._load_all_skills()

        logger.info("Skills 已重新加载")
    
    def start_file_watcher(self, rules_dir: Path | None = None, 
                           rule_manager: "RuleManager | None" = None,
                           debounce_seconds: float = 1.0) -> bool:
        """
        启动文件监控器
        
        Args:
            rules_dir: rules目录路径（可选）
            rule_manager: RuleManager实例（可选）
            debounce_seconds: 防抖时间（秒）
        
        Returns:
            True 如果启动成功
        """
        try:
            # 如果已有监控器，先停止
            if self._file_watcher:
                self._file_watcher.stop()
            
            # 使用传入的参数或初始化时的参数
            rules_dir = rules_dir or self._rules_dir
            rule_manager = rule_manager or self._rule_manager
            
            if not rules_dir:
                logger.warning("未提供rules目录，跳过rules监控")
                return False
            
            # 创建文件监控器
            self._file_watcher = SkillRuleWatcher(
                skills_dir=self.skills_dir,
                rules_dir=rules_dir,
                skills_callback=self._on_skills_changed,
                rules_callback=self._on_rules_changed if rule_manager else lambda: None,
                debounce_seconds=debounce_seconds
            )
            
            # 启动监控
            success = self._file_watcher.start()
            if success:
                logger.info("文件监控器已启动")
            return success
            
        except Exception as e:
            logger.error(f"启动文件监控器失败: {e}")
            return False
    
    def stop_file_watcher(self):
        """停止文件监控器"""
        if self._file_watcher:
            self._file_watcher.stop()
            self._file_watcher = None
            logger.info("文件监控器已停止")
    
    def _on_skills_changed(self):
        """skills目录变化时的回调"""
        logger.info("检测到skills目录变化，重新加载...")
        self.reload()
    
    def _on_rules_changed(self):
        """rules目录变化时的回调"""
        logger.info("检测到rules目录变化，重新加载...")
        if self._rule_manager:
            self._rule_manager.reload()
    
    def get_file_watcher_status(self) -> dict:
        """获取文件监控器状态"""
        if self._file_watcher:
            return self._file_watcher.get_status()
        return {"running": False}

    def get_skill(self, skill_id: str) -> Skill | None:
        """获取指定 skill"""
        return self._skills.get(skill_id)

    @staticmethod
    def _category_value(skill: Skill) -> str:
        return (
            skill.category.value
            if isinstance(skill.category, SkillCategory)
            else str(skill.category)
        )

    def _attach_provenance(self, skill: Skill) -> None:
        record = self.provenance_store.get("skill", skill.id)
        owner = str(skill.metadata.get("resource_owner") or "user")
        raw_dir = skill.metadata.get("skill_dir")
        skill_path = Path(raw_dir) / "SKILL.md" if isinstance(raw_dir, str) else None
        current_hash = ""
        if skill_path is not None and skill_path.is_file():
            current_hash = hashlib.sha256(skill_path.read_bytes()).hexdigest()

        if owner == BUILTIN_SKILL_OWNER:
            record = {
                "resource_type": "skill",
                "local_id": skill.id,
                "source": {"kind": "core"},
                "package": {"sha256": current_hash, "version": skill.version},
                "installed_at": None,
            }
            skill.metadata["resource_owner"] = "core"
            skill.metadata["resource_read_only"] = True
        elif owner == MARKETPLACE_SKILL_OWNER:
            source = record.get("source") if isinstance(record, dict) else None
            if not isinstance(source, dict) or source.get("kind") != "marketplace":
                record = {
                    "resource_type": "skill",
                    "local_id": skill.id,
                    "source": {"kind": "marketplace"},
                    "package": {},
                    "installed_at": None,
                }
                skill.validation_warnings.append(
                    "资源广场溯源记录缺失，已按只读资源加载"
                )
            skill.metadata["resource_owner"] = "marketplace"
            skill.metadata["resource_read_only"] = True
        elif owner != "user":
            record = {
                "resource_type": "skill",
                "local_id": skill.id,
                "source": {"kind": "plugin", "plugin_id": owner},
                "package": {"version": skill.version},
                "installed_at": None,
            }
        elif record is None or self.uses_source_owned_roots:
            source: dict[str, Any] = {"kind": "local"}
            package: dict[str, Any] = {}
            record = {
                "resource_type": "skill",
                "local_id": skill.id,
                "source": source,
                "package": package,
                "installed_at": None,
            }

        package = record.get("package") if isinstance(record, dict) else {}
        package = package if isinstance(package, dict) else {}
        base_hash = package.get("sha256")
        skill.metadata["provenance"] = record
        skill.metadata["local_modified"] = bool(
            isinstance(base_hash, str)
            and base_hash
            and current_hash
            and base_hash != current_hash
        )

    def list_all(self, enabled_only: bool = False) -> list[Skill]:
        """列出所有 skills"""
        skills = list(self._skills.values())
        if enabled_only:
            skills = [s for s in skills if s.enabled]
        return sorted(skills, key=lambda s: (-s.priority, s.name))

    def list_by_category(self, category: SkillCategory, enabled_only: bool = False) -> list[Skill]:
        """按分类列出 skills"""
        skills = [s for s in self._skills.values() if s.category == category]
        if enabled_only:
            skills = [s for s in skills if s.enabled]
        return sorted(skills, key=lambda s: (-s.priority, s.name))

    def list_by_agent_type(
        self,
        agent_type: str,
        enabled_only: bool = True,
        auto_inject_only: bool = False,
        workflow_context: bool = False,
        visible_skill_group_ids: list[str] | None = None,
    ) -> list[Skill]:
        """
        获取适用于指定 agent 类型的 skills
        
        Args:
            agent_type: agent 类型（如 "subagent"）
            enabled_only: 是否只返回启用的 skills
            auto_inject_only: 是否只返回标记为自动注入的 skills
            workflow_context: 是否为工作流上下文（影响 workflow_only skills 可见性）
            visible_skill_group_ids: None 不限制；空列表不返回任何 skill；
                非空时只返回属组相交的 skill
        
        Returns:
            按优先级排序的 skill 列表
        """
        skills = [
            s for s in self._skills.values()
            if s.matches_agent_type(agent_type)
        ]
        if enabled_only:
            skills = [s for s in skills if s.enabled]
        
        # workflow_only 过滤：仅在 workflow_context=True 时可见
        if not workflow_context:
            skills = [s for s in skills if not s.workflow_only]

        if visible_skill_group_ids is not None:
            if not visible_skill_group_ids:
                skills = []
            else:
                visible = set(visible_skill_group_ids)
                skills = [
                    skill
                    for skill in skills
                    if visible
                    & set(
                        self.config_manager.get_skill_group_ids(skill.id)
                        if self.config_manager
                        else ["default"]
                    )
                ]
        
        if auto_inject_only and self.config_manager:
            skills = [s for s in skills if self.config_manager.should_auto_inject(s.id)]
        
        return sorted(skills, key=lambda s: (-s.priority, s.name))

    def build_discovery_section(
        self,
        agent_type: str,
        workflow_context: bool = False,
        visible_skill_group_ids: list[str] | None = None,
    ) -> str:
        """
        构建 Discovery 阶段的 skills 列表（仅 name + description）
        
        这是最轻量级的形式，用于让 agent 知道有哪些 skills 可用。
        预计每个 skill 约 50-100 tokens。
        
        Args:
            agent_type: agent 类型
            workflow_context: 是否为工作流上下文
        
        Returns:
            格式化的 markdown 文本
        """
        skills = self.list_by_agent_type(
            agent_type,
            enabled_only=True,
            workflow_context=workflow_context,
            visible_skill_group_ids=visible_skill_group_ids,
        )
        if not skills:
            return ""
        
        parts = []
        
        for skill in skills:
            parts.append(f"## {skill.name}")
            parts.append(f"**ID**: `{skill.id}`")
            parts.append(f"**描述**: {skill.description}\n")
        
        return "\n".join(parts)

    def build_auto_inject_section(self, skill_ids: list[str]) -> str:
        """
        构建自动注入的 skills 头部元数据（仅 YAML frontmatter）

        与 build_activation_section 不同，此方法只注入 skill 的头部元数据
        （name、description、category、priority、version、author、tags 等），
        不包含 skill 的完整 Markdown body 内容。

        Args:
            skill_ids: 要注入的 skill ID 列表

        Returns:
            格式化的 markdown 文本，无有效 skill 时返回空字符串
        """
        # 过滤出存在且已启用的 skill
        active_skills = []
        for skill_id in skill_ids:
            skill = self._skills.get(skill_id)
            if skill and skill.enabled:
                active_skills.append(skill)

        if not active_skills:
            return ""

        parts = []
        for skill in active_skills:
            parts.append(f"## {skill.name} (`{skill.id}`)\n")
            parts.append(f"**描述**: {skill.description}")
            parts.append(f"- **分类**: {self._category_value(skill)}")
            parts.append(f"- **优先级**: {skill.priority}")
            if skill.version:
                parts.append(f"- **版本**: {skill.version}")
            if skill.author:
                parts.append(f"- **作者**: {skill.author}")
            if skill.tags:
                parts.append(f"- **标签**: {', '.join(skill.tags)}")
            if skill.agent_types:
                parts.append(f"- **适用 Agent**: {', '.join(skill.agent_types)}")
            parts.append("")

        return "\n".join(parts)

    def build_activation_section(self, skill_ids: list[str]) -> str:
        """
        构建 Activation 阶段的 skills 内容（完整 SKILL.md）
        
        当 agent 决定使用某个 skill 时，加载完整的指令内容。
        建议每个 skill < 5000 tokens（约 500 行）。
        
        Args:
            skill_ids: 要激活的 skill ID 列表
        
        Returns:
            格式化的 markdown 文本，无有效 skill 时返回空字符串
        """
        # 过滤出存在且已启用的 skill
        active_skills = []
        for skill_id in skill_ids:
            skill = self._skills.get(skill_id)
            if skill and skill.enabled:
                active_skills.append(skill)
        
        if not active_skills:
            return ""
        
        parts = ["# Activated Skills\n"]
        for skill in active_skills:
            parts.append(f"## {skill.name} (`{skill.id}`)\n")
            parts.append(skill.content)
            parts.append("\n---\n")
        
        return "\n".join(parts)

    def build_skills_section(
        self,
        agent_type: str,
        mode: str = "discovery",
        workflow_context: bool = False,
        visible_skill_group_ids: list[str] | None = None,
    ) -> str:
        """
        为指定 agent 类型构建 skills section 内容
        
        Args:
            agent_type: agent 类型
            mode: 披露模式
                - "discovery": 仅列出可用 skills（轻量级）
                - "full": 包含所有适用 skills 的完整内容（重量级）
                - "auto_inject": 仅包含标记为自动注入的 skills（完整内容）
            workflow_context: 是否为工作流上下文
            visible_skill_group_ids: Agent 可见技能组；空列表表示不注入
        
        Returns:
            格式化的 markdown 文本
        """
        if mode == "discovery":
            return self.build_discovery_section(
                agent_type,
                workflow_context=workflow_context,
                visible_skill_group_ids=visible_skill_group_ids,
            )
        elif mode == "full":
            skills = self.list_by_agent_type(
                agent_type,
                enabled_only=True,
                workflow_context=workflow_context,
                visible_skill_group_ids=visible_skill_group_ids,
            )
            skill_ids = [s.id for s in skills]
            return self.build_activation_section(skill_ids)
        elif mode == "auto_inject":
            # 只注入标记为自动注入的 skills（仅头部元数据，不含全文）
            skills = self.list_by_agent_type(
                agent_type,
                enabled_only=True,
                auto_inject_only=True,
                workflow_context=workflow_context,
                visible_skill_group_ids=visible_skill_group_ids,
            )
            skill_ids = [s.id for s in skills]
            return self.build_auto_inject_section(skill_ids)
        else:
            logger.warning(f"未知的 mode: {mode}，使用 discovery")
            return self.build_discovery_section(
                agent_type,
                workflow_context=workflow_context,
                visible_skill_group_ids=visible_skill_group_ids,
            )

    def get_visible_skill(
        self,
        skill_id: str,
        agent_type: str,
        *,
        workflow_context: bool = False,
        visible_skill_group_ids: list[str] | None = None,
    ) -> Skill | None:
        """返回对指定调用方可见的 skill；不可见时与不存在相同，返回 None。"""
        for skill in self.list_by_agent_type(
            agent_type,
            enabled_only=True,
            workflow_context=workflow_context,
            visible_skill_group_ids=visible_skill_group_ids,
        ):
            if skill.id == skill_id:
                return skill
        return None

    def _skill_root(self, skill_id: str) -> Path | None:
        skill = self._skills.get(skill_id)
        if not skill:
            return None
        raw_skill_dir = skill.metadata.get("skill_dir")
        if not isinstance(raw_skill_dir, str) or not raw_skill_dir:
            return None
        try:
            root = Path(raw_skill_dir).resolve()
        except OSError:
            return None
        if not root.is_dir():
            return None
        return root

    def list_skill_resource_paths(self, skill_id: str) -> list[str]:
        """列出 skill 目录内 scripts/references/assets 下的普通文件。

        不遍历符号链接目录，并排除指向目录外的文件链接。
        """
        root = self._skill_root(skill_id)
        if root is None:
            return []
        return _list_contained_resource_paths(root)

    def get_skill_file(self, skill_id: str, file_path: str) -> str | None:
        """
        获取 skill 目录中的文件内容（Execution 阶段）
        
        用于按需加载 scripts/references/assets 中的文件。
        
        Args:
            skill_id: skill ID
            file_path: 相对于 skill 目录的文件路径（如 "scripts/extract.py"）
        
        Returns:
            文件内容，如果文件不存在、越界或经符号链接逃逸则返回 None
        """
        skill = self._skills.get(skill_id)
        if not skill:
            logger.warning(f"Skill 不存在: {skill_id}")
            return None

        root = self._skill_root(skill_id)
        if root is None:
            logger.warning(f"Skill 目录不存在: {skill_id}")
            return None

        file_full_path = _resolve_contained_regular_file(root, file_path)
        if file_full_path is None:
            logger.warning(f"Skill 资源不可读: {skill_id} {file_path}")
            return None

        try:
            return file_full_path.read_text(encoding="utf-8")
        except Exception as e:
            logger.error(f"读取文件失败 {file_full_path}: {e}")
            return None

    def get_skills_summary(self, agent_type: str | None = None) -> list[dict]:
        """
        获取 skills 摘要信息（用于 API 和前端展示）
        
        Args:
            agent_type: 可选，筛选适用于指定 agent 类型的 skills
        
        Returns:
            skill 摘要列表
        """
        if agent_type:
            skills = self.list_by_agent_type(agent_type, enabled_only=False)
        else:
            skills = self.list_all(enabled_only=False)
        
        result = []
        for s in skills:
            summary = {
                "id": s.id,
                "name": s.name,
                "description": s.description,
                "category": self._category_value(s),
                "agent_types": s.agent_types,
                "workflow_only": s.workflow_only,
                "priority": s.priority,
                "tags": s.tags,
                "enabled": s.enabled,
                "version": s.version,
                "author": s.author,
                "language": s.language,
                "scope": s.scope,
                "license": s.license,
                "compatibility": s.compatibility,
                "requires_core": s.requires_core,
                "allowed_tools": s.allowed_tools,
                "required_tools": s.required_tools,
                "required_plugins": s.required_plugins,
                "required_apps": s.required_apps,
                "validation_warnings": s.validation_warnings,
                "provenance": s.metadata.get("provenance"),
                "local_modified": s.metadata.get("local_modified", False),
                "content_length": len(s.content),
                "has_scripts": s.metadata.get("has_scripts", False),
                "has_references": s.metadata.get("has_references", False),
                "has_assets": s.metadata.get("has_assets", False),
                "resource_owner": s.metadata.get("resource_owner", "user"),
                "resource_read_only": s.metadata.get(
                    "resource_read_only",
                    False,
                ),
            }
            
            # 添加配置信息
            if self.config_manager:
                summary["auto_inject"] = self.config_manager.should_auto_inject(s.id)
                summary["group_ids"] = self.config_manager.get_skill_group_ids(s.id)
                # config 中的 workflow_only 覆盖 frontmatter 默认值
                wf_only = self.config_manager.get_workflow_only(s.id)
                if wf_only is not None:
                    summary["workflow_only"] = wf_only
                summary["scope_override"] = self.config_manager.get_scope_override(s.id)
            else:
                summary["auto_inject"] = False
                summary["group_ids"] = []
            
            result.append(summary)
        
        return result

    @staticmethod
    def from_raw_content(raw_content: str) -> Skill | None:
        """
        从 LLM 产出的完整 SKILL.md 文本（含 YAML frontmatter）解析为 Skill 对象。

        这是 LLM 创建技能的统一入口：LLM 产出完整的 SKILL.md 文本，
        此方法解析并返回 Skill 对象，后续由 create_skill 保存到磁盘。

        Skill 对象构建逻辑委托给 SkillLoader._build_skill_from_parsed()，
        保证与 _load_skill_dir 产出结构一致（含 skill_dir / has_scripts 等元数据字段，
        值为空/False —— 这些字段由 save_skill 在保存时填充）。

        Args:
            raw_content: LLM 产出的完整 SKILL.md 内容（frontmatter + body）

        Returns:
            Skill 对象，解析失败返回 None
        """
        try:
            frontmatter, body = SkillLoader._parse_skill_md(raw_content)
        except ValueError as e:
            logger.error(f"from_raw_content: {e}")
            return None

        try:
            return SkillLoader._build_skill_from_parsed(frontmatter, body)
        except Exception as e:
            logger.error(f"from_raw_content 解析失败: {e}")
            return None

    def create_skill(self, skill_data: dict) -> Skill:
        """创建新 skill"""
        skill = Skill.from_dict(skill_data)
        self._assert_plugin_writable(skill.id, skill_data, operation="create")
        self.loader.save_skill(skill)
        if self.config_manager:
            self.config_manager.sync_with_directory(
                [*self._skills.keys(), skill.id],
                defaults={skill.id: {"priority": skill.priority}},
            )
            self.config_manager.set_enabled(skill.id, skill.enabled)
            self.config_manager.set_priority(skill.id, skill.priority)
            self.config_manager.set_auto_inject(skill.id, True)
        self._attach_provenance(skill)
        self._skills[skill.id] = skill
        logger.info(f"已创建 skill: {skill.id}")
        return skill

    # 可更新字段白名单，防止意外修改 id、created_at、metadata 等不可变字段
    _ALLOWED_UPDATE_FIELDS = frozenset({
        "name", "description", "content", "version", "author", "category",
        "language", "scope", "license", "compatibility", "requires_core",
        "allowed_tools", "required_tools", "required_plugins", "required_apps",
        "agent_types", "tags",
    })

    def _assert_plugin_writable(self, skill_id, fields=(), *, operation="update"):
        if self.config_manager:
            self.config_manager.assert_writable("skills", skill_id, fields, operation=operation)
        skill = self._skills.get(skill_id)
        owner = skill.metadata.get("resource_owner") if skill else None
        provenance = skill.metadata.get("provenance", {}) if skill else {}
        if provenance.get("source", {}).get("kind") == "plugin":
            raise ResourceReadOnlyError("skills", "skills", skill_id, owner, fields, operation)

    def update_skill(self, skill_id: str, updates: dict) -> Skill | None:
        """更新 skill"""
        self._assert_plugin_writable(skill_id, updates)
        skill = self._skills.get(skill_id)
        if not skill:
            logger.warning(f"Skill 不存在: {skill_id}")
            return None
        if skill.metadata.get("resource_read_only"):
            owner = str(skill.metadata.get("resource_owner") or "受管")
            raise PermissionError(
                f"{owner} Skill 是只读资源，不能直接修改: {skill_id}"
            )

        # 白名单过滤：仅更新允许的字段
        for key, value in updates.items():
            if key in self._ALLOWED_UPDATE_FIELDS:
                if key == "scope" and value not in {"all", "workflow"}:
                    raise ValueError("Skill scope 必须是 all 或 workflow")
                setattr(skill, key, value)
            else:
                logger.warning(f"忽略不允许更新的字段: {key}")

        # 更新时间戳
        skill.updated_at = datetime.now(timezone.utc).isoformat()

        # 保存到文件
        self.loader.save_skill(skill)
        self._attach_provenance(skill)
        scope_override = (
            self.config_manager.get_scope_override(skill.id)
            if self.config_manager
            else None
        )
        skill.workflow_only = (scope_override or skill.scope) == "workflow"
        logger.info(f"已更新 skill: {skill_id}")
        return skill

    def delete_skill(self, skill_id: str) -> bool:
        """删除 skill"""
        self._assert_plugin_writable(skill_id, operation="delete")
        skill = self._skills.get(skill_id)
        if not skill:
            logger.warning(f"Skill 不存在: {skill_id}")
            return False
        provenance = skill.metadata.get("provenance")
        source = provenance.get("source", {}) if isinstance(provenance, dict) else {}
        source_kind = source.get("kind") if isinstance(source, dict) else None
        if source_kind in {"core", "plugin"}:
            raise PermissionError(
                f"{source_kind} Skill 是只读资源，不能直接删除: {skill_id}"
            )

        if source_kind == "marketplace":
            raw_skill_dir = skill.metadata.get("skill_dir")
            if not isinstance(raw_skill_dir, str):
                raise PermissionError("资源广场 Skill 缺少受管目录")
            skill_dir = Path(raw_skill_dir).resolve()
            try:
                if skill_dir.parent != self.marketplace_skills_dir.resolve():
                    raise PermissionError("资源广场 Skill 路径不在受管目录中")
            except OSError as exc:
                raise PermissionError("无法验证资源广场 Skill 路径") from exc
            if skill_dir.exists():
                shutil.rmtree(skill_dir)
            success = True
        else:
            success = self.loader.delete_skill(skill_id)
        if success:
            del self._skills[skill_id]
            self.provenance_store.remove("skill", skill_id)
            if self.config_manager is not None:
                self.config_manager.remove_skill(skill_id)
            logger.info(f"已删除 skill: {skill_id}")
        return success

    def toggle_skill(self, skill_id: str, enabled: bool) -> bool:
        """启用/禁用 skill。

        enabled 状态仅存储在 config_manager 中（SKILL.md 不持久化该字段），
        因此无需调用 save_skill 重写 SKILL.md。
        """
        skill = self._skills.get(skill_id)
        if not skill:
            return False
        self._assert_plugin_writable(skill_id, ["enabled"])
        if self.config_manager and not self.config_manager.set_enabled(skill_id, enabled):
            return False
        skill.enabled = enabled
        logger.info(f"Skill {skill_id} 已{'启用' if enabled else '禁用'}")
        return True

    def get_stats(self) -> dict:
        """获取统计信息"""
        all_skills = list(self._skills.values())
        enabled_count = sum(1 for s in all_skills if s.enabled)
        
        by_category: dict[str, int] = {}
        for skill in all_skills:
            category = self._category_value(skill)
            by_category[category] = by_category.get(category, 0) + 1
        
        return {
            "total": len(all_skills),
            "enabled": enabled_count,
            "disabled": len(all_skills) - enabled_count,
            "by_category": by_category,
        }

    def initialize_if_empty(self):
        """如果没有任何 skill，创建示例 skills"""
        if not self._skills:
            logger.info("检测到空 skills 目录，创建示例 skills...")
            self.loader.create_example_skills()
            self._load_all_skills()
