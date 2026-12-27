import json
import os
import sys
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from dotenv import load_dotenv

from src.core.default_resources import DEFAULT_RESOURCES_DIR, provision_core_skills
from src.database.settings import (
    load_database_settings,
    session_index_enabled,
)
from src.environment import get_determinflow_env
from src.resources.config_paths import resource_config_dir
from src.skills.storage import SkillStorageLayout, migrate_legacy_skill_layout

load_dotenv()

logger = logging.getLogger(__name__)

# 项目根目录（从 src/ 回溯到项目根）
BASE_DIR = Path(__file__).parent.parent

# 运行数据可重定向，便于测试实例、容器和多环境隔离。
DATA_DIR = Path(get_determinflow_env("DATA_DIR", str(BASE_DIR / "data"))).expanduser().resolve()
LOGS_DIR = Path(get_determinflow_env("LOGS_DIR", str(BASE_DIR / "logs"))).expanduser().resolve()
CONFIG_DIR = Path(get_determinflow_env("CONFIG_DIR", str(BASE_DIR / "config"))).expanduser().resolve()
RESOURCE_CONFIG_DIR = resource_config_dir(CONFIG_DIR)
RESOURCE_OVERRIDES_DIR = RESOURCE_CONFIG_DIR / "extension-overrides"
SKILLS_DIR = DATA_DIR / "skills"
SKILL_STORAGE = SkillStorageLayout.from_root(SKILLS_DIR)
BUILTIN_SKILLS_DIR = SKILL_STORAGE.builtin
LOCAL_SKILLS_DIR = SKILL_STORAGE.local
MARKETPLACE_SKILLS_DIR = SKILL_STORAGE.marketplace
RULES_DIR = DATA_DIR / "rules"
SCRIPT_LIBRARY_DIR = DATA_DIR / "script-library"
PLUGINS_DIR = DATA_DIR / "plugins"
SKILLS_CONFIG_FILE = CONFIG_DIR / "skills_config.json"
RULES_CONFIG_FILE = CONFIG_DIR / "rules_config.json"
PROMPTS_CONFIG_FILE = CONFIG_DIR / "prompts_config.json"
TOOL_GROUPS_CONFIG_FILE = CONFIG_DIR / "tool_groups_config.json"
AGENTS_CONFIG_FILE = RESOURCE_CONFIG_DIR / "agents_config.json"
PRESET_PHRASES_FILE = CONFIG_DIR / "preset_phrases.json"
SYSTEM_PROMPT_FILE = DATA_DIR / "system_prompt.json"
PROMPT_HISTORY_FILE = DATA_DIR / "prompt_history.json"
SETTINGS_CONFIG_FILE = CONFIG_DIR / "settings.json"
USER_INJECTION_CONFIG_FILE = CONFIG_DIR / "user_injection_config.json"
LLM_PRICING_CONFIG_FILE = CONFIG_DIR / "llm_pricing.json"


def _load_settings() -> dict[str, Any]:
    """加载 config/settings.json 作为默认值。"""
    if not SETTINGS_CONFIG_FILE.exists():
        return {}
    try:
        with open(SETTINGS_CONFIG_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        # 展平分组结构: {"coding": {"KEY": val}} → {"KEY": val}
        flat: dict[str, Any] = {}
        for group, items in raw.items():
            if isinstance(items, dict):
                for key, val in items.items():
                    flat[key] = val
        return flat
    except json.JSONDecodeError as e:
        logger.warning(f"settings.json 格式错误，使用空配置: {e}")
        return {}
    except (PermissionError, OSError) as e:
        logger.error(f"settings.json 无法读取（权限/IO 错误）: {e}")
        return {}
    except UnicodeDecodeError as e:
        logger.error(f"settings.json 编码错误: {e}")
        return {}
    except MemoryError:
        logger.error("settings.json 文件过大，内存不足")
        return {}


def _get_config_value(key: str, default: Any) -> Any:
    """获取配置值：环境变量 > settings.json > 默认值。"""
    env_val = os.getenv(key)
    if env_val is not None:
        return env_val
    settings_val = _settings_defaults.get(key)
    if settings_val is not None:
        return settings_val
    return default


def _get_int_config(key: str, default: int) -> int:
    """获取整数配置值，解析失败时返回默认值。"""
    try:
        return int(_get_config_value(key, str(default)))
    except (ValueError, TypeError):
        logger.warning(f"配置项 {key} 不是有效整数，使用默认值 {default}")
        return default


def _get_determinflow_int_config(key: str, default: int) -> int:
    """Read a current/legacy prefixed integer before settings.json fallback."""
    raw = get_determinflow_env(
        key,
        str(_get_config_value(key, default)),
    )
    try:
        return int(raw)
    except (ValueError, TypeError):
        logger.warning(f"配置项 {key} 不是有效整数，使用默认值 {default}")
        return default


def _get_bool_config(key: str, default: bool) -> bool:
    """获取布尔配置值，支持 true/false/1/0/yes/no（不区分大小写）。"""
    raw = _get_config_value(key, str(default).lower())
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in ("true", "1", "yes", "on")


# 加载 settings.json 默认值（module-level，只加载一次）
_settings_defaults = _load_settings()

# 多 Agent 会话管理参数
MAX_SUB_SESSIONS = _get_int_config("MAX_SUB_SESSIONS", 5)
SUB_AGENT_MAX_ROUNDS = _get_int_config("SUB_AGENT_MAX_ROUNDS", 10)
START_SESSION_MAX_DEPTH = 2
START_SESSION_MAX_CONCURRENT_CHILDREN = 3
USER_INPUT_WAIT_SECONDS = 600
SESSION_PROPOSAL_TTL_SECONDS = 7 * 24 * 3600
SESSION_CACHE_MAX_ENTRIES = max(1, _get_int_config("SESSION_CACHE_MAX_ENTRIES", 64))
SESSION_HISTORY_MAX_ENTRIES = max(
    0,
    _get_int_config("SESSION_HISTORY_MAX_ENTRIES", 1000),
)
SESSIONS_DIR = DATA_DIR / "sessions"

# 工作流编排
WORKFLOWS_DIR = DATA_DIR / "workflows"
WORKFLOW_WORKSPACES_DIR = DATA_DIR / "workspaces"
WORKFLOW_MAX_PARALLEL_NODES = _get_int_config("WORKFLOW_MAX_PARALLEL_NODES", 3)
WORKFLOW_NODE_TIMEOUT_SECONDS = _get_int_config("WORKFLOW_NODE_TIMEOUT_SECONDS", 1800)
WORKFLOW_EXECUTOR_MODE = str(
    get_determinflow_env(
        "WORKFLOW_EXECUTOR_MODE",
        str(_get_config_value("WORKFLOW_EXECUTOR_MODE", "inline")),
    )
).strip().lower()
if WORKFLOW_EXECUTOR_MODE not in {"inline", "process"}:
    raise ValueError(
        "WORKFLOW_EXECUTOR_MODE 必须是 inline 或 process，当前为 "
        f"{WORKFLOW_EXECUTOR_MODE!r}"
    )
try:
    WORKFLOW_EXECUTOR_COUNT = int(get_determinflow_env(
        "WORKFLOW_EXECUTOR_COUNT",
        str(_get_config_value("WORKFLOW_EXECUTOR_COUNT", 1)),
    ))
except (TypeError, ValueError) as exc:
    raise ValueError("WORKFLOW_EXECUTOR_COUNT 必须是整数") from exc
if not 1 <= WORKFLOW_EXECUTOR_COUNT <= 32:
    raise ValueError(
        "WORKFLOW_EXECUTOR_COUNT 必须在 1 到 32 之间，当前为 "
        f"{WORKFLOW_EXECUTOR_COUNT!r}"
    )
WORKFLOW_EXECUTOR_RECOVERY_TIMEOUT_SECONDS = _get_determinflow_int_config(
    "WORKFLOW_EXECUTOR_RECOVERY_TIMEOUT_SECONDS",
    180,
)
if not 30 <= WORKFLOW_EXECUTOR_RECOVERY_TIMEOUT_SECONDS <= 900:
    raise ValueError(
        "WORKFLOW_EXECUTOR_RECOVERY_TIMEOUT_SECONDS 必须在 30 到 900 秒之间，当前为 "
        f"{WORKFLOW_EXECUTOR_RECOVERY_TIMEOUT_SECONDS!r}"
    )
WORKFLOW_EXECUTOR_STARTUP_TIMEOUT_SECONDS = _get_determinflow_int_config(
    "WORKFLOW_EXECUTOR_STARTUP_TIMEOUT_SECONDS",
    300,
)
if not 30 <= WORKFLOW_EXECUTOR_STARTUP_TIMEOUT_SECONDS <= 900:
    raise ValueError(
        "WORKFLOW_EXECUTOR_STARTUP_TIMEOUT_SECONDS 必须在 30 到 900 秒之间，当前为 "
        f"{WORKFLOW_EXECUTOR_STARTUP_TIMEOUT_SECONDS!r}"
    )


# 原生检查点与会话索引共用解析后的数据库位置。检查点开关只决定是否打开
# 原生 saver。新安装使用 data/df.sqlite。只有旧的 checkpoints.sqlite、
# 没有 df.sqlite 时，继续使用旧文件且不移动它。两个默认文件同时存在
# 且没有显式路径时，配置直接拒绝。显式的新旧配置不一致时也拒绝启动。
_CHECKPOINT_TRUE = {"true", "1", "yes", "on"}
PROCESS_EXECUTOR_REJECTED = (
    "社区版只支持单进程执行器，不能在会话检查点打开时使用多进程执行器。"
    "请把 .env 里的 DETERMINFLOW_WORKFLOW_EXECUTOR_MODE 改成 inline（单进程），再重新启动。"
    "沿用 v1 的 .env 会遇到这个错误：v1 的 .env.example 把它写成了 process（多进程）"
)


@dataclass(frozen=True)
class SessionCheckpointSettings:
    """当前进程的会话检查点配置。"""

    enabled: bool
    sqlite_path: Path
    pool_max_size: int
    pool_timeout_seconds: float
    executor_mode: str
    standalone_enabled: bool = True
    workflow_enabled: bool = True
    cron_enabled: bool = True

    def __repr__(self) -> str:
        return (
            "SessionCheckpointSettings("
            f"enabled={self.enabled!r}, "
            f"sqlite_path={str(self.sqlite_path)!r}, "
            f"pool_max_size={self.pool_max_size!r}, "
            f"pool_timeout_seconds={self.pool_timeout_seconds!r}, "
            f"executor_mode={self.executor_mode!r})"
        )

    def cache_key(self) -> tuple[object, ...]:
        return (
            self.enabled,
            str(self.sqlite_path),
            self.pool_max_size,
            self.pool_timeout_seconds,
            self.executor_mode,
        )


def _checkpoint_lookup(
    source: Mapping[str, str],
    key: str,
    default: Any,
    *,
    use_settings: bool,
    secret: bool = False,
) -> Any:
    if key in source and source[key] is not None:
        return source[key]
    if use_settings and not secret:
        settings_value = _settings_defaults.get(key)
        if settings_value is not None:
            return settings_value
    return default


def _checkpoint_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in _CHECKPOINT_TRUE


def load_session_checkpoint_settings(
    environ: Mapping[str, str] | None = None,
    *,
    data_dir: Path | None = None,
    executor_mode: str | None = None,
) -> SessionCheckpointSettings:
    """读取检查点开关，并复用已解析的数据库位置。不连接数据库。"""

    if environ is None:
        source: Mapping[str, str] = os.environ
        use_settings = True
        database_environ = None
        defaults = _settings_defaults
    else:
        source = environ
        use_settings = False
        database_environ = environ
        defaults = None

    def lookup(key: str, default: Any) -> Any:
        return _checkpoint_lookup(
            source,
            key,
            default,
            use_settings=use_settings,
        )

    root = DATA_DIR if data_dir is None else Path(data_dir)
    mode = WORKFLOW_EXECUTOR_MODE if executor_mode is None else str(executor_mode)
    mode = mode.strip().lower()
    if mode not in {"inline", "process"}:
        raise ValueError(
            "WORKFLOW_EXECUTOR_MODE 必须是 inline 或 process，"
            f"当前为 {mode!r}"
        )
    database = load_database_settings(
        database_environ,
        data_dir=root,
        settings_defaults=defaults,
    )
    enabled = _checkpoint_bool(lookup("SESSION_CHECKPOINT_ENABLED", "true"))
    if enabled and (
        mode != "inline" or source.get("DETERMINFLOW_RUNTIME_ROLE") == "workflow-executor"
    ):
        raise ValueError(PROCESS_EXECUTOR_REJECTED)
    return SessionCheckpointSettings(
        enabled=enabled,
        sqlite_path=database.sqlite_path,
        pool_max_size=database.pool_max_size,
        pool_timeout_seconds=database.pool_timeout_seconds,
        executor_mode=mode,
        **{
            f"{kind}_enabled": _checkpoint_bool(lookup(
                f"SESSION_CHECKPOINT_{kind.upper()}_ENABLED", "true",
            ))
            for kind in ("standalone", "workflow", "cron")
        },
    )


DATABASE = load_database_settings(
    data_dir=DATA_DIR,
    settings_defaults=_settings_defaults,
)
SESSION_INDEX_ENABLED = session_index_enabled(
    settings_defaults=_settings_defaults,
)
SESSION_CHECKPOINT = load_session_checkpoint_settings()
SESSION_CHECKPOINT_ENABLED = SESSION_CHECKPOINT.enabled
SESSION_CHECKPOINT_STANDALONE_ENABLED = SESSION_CHECKPOINT.standalone_enabled
SESSION_CHECKPOINT_WORKFLOW_ENABLED = SESSION_CHECKPOINT.workflow_enabled
SESSION_CHECKPOINT_CRON_ENABLED = SESSION_CHECKPOINT.cron_enabled
SESSION_CHECKPOINT_SQLITE_PATH = SESSION_CHECKPOINT.sqlite_path
SESSION_CHECKPOINT_POOL_MAX_SIZE = SESSION_CHECKPOINT.pool_max_size
SESSION_CHECKPOINT_POOL_TIMEOUT_SECONDS = SESSION_CHECKPOINT.pool_timeout_seconds

from src.core.tool_timeout_config import parse_sync_tool_timeouts
SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_SECONDS, SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_OVERRIDES = parse_sync_tool_timeouts(
    _checkpoint_lookup(os.environ, "SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_SECONDS", 60, use_settings=True),
    _checkpoint_lookup(os.environ, "SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_OVERRIDES", {}, use_settings=True),
)

ROUNDTABLE_MAX_SEATS = _get_int_config("ROUNDTABLE_MAX_SEATS", 6)
# 设置页不再展示这一项，仍作为 MAX_TOOL_ROUNDS 的缺省值。旧 settings.json 里的值继续生效。
ROUNDTABLE_SEAT_MAX_TOOL_ROUNDS = _get_int_config("ROUNDTABLE_SEAT_MAX_TOOL_ROUNDS", 3)
MAX_TOOL_ROUNDS = _get_int_config("MAX_TOOL_ROUNDS", ROUNDTABLE_SEAT_MAX_TOOL_ROUNDS)
ROUNDTABLE_MAX_IDLE_CYCLES = _get_int_config("ROUNDTABLE_MAX_IDLE_CYCLES", 50)

MAX_CONTEXT_TOKENS = _get_int_config("MAX_CONTEXT_TOKENS", 256000)

LANGGRAPH_RECURSION_LIMIT = _get_int_config("LANGGRAPH_RECURSION_LIMIT", 25)

CODING_TOOLS_ENABLED = _get_bool_config("CODING_TOOLS_ENABLED", True)
CODING_PATH_SANDBOX_ENABLED = _get_bool_config("CODING_PATH_SANDBOX_ENABLED", False)
CODING_WORKSPACE_BASE = _get_config_value("CODING_WORKSPACE_BASE", "data/workspaces")
CODING_CMD_MODE = _get_config_value("CODING_CMD_MODE", "whitelist")
CODING_CMD_BLACKLIST = _get_config_value("CODING_CMD_BLACKLIST", "rm -rf /,format,mkfs,dd if=")
CODING_CMD_WHITELIST = _get_config_value("CODING_CMD_WHITELIST", "npm,node,python,pip,git,ls,cat,echo,cd,mkdir,cp,mv")
CODING_CMD_TIMEOUT = _get_int_config("CODING_CMD_TIMEOUT", 60)
CODING_APPROVAL_TIMEOUT = _get_int_config("CODING_APPROVAL_TIMEOUT", 60)
CODING_MAX_FILE_SIZE = _get_int_config("CODING_MAX_FILE_SIZE", 1048576)
CODING_WORKSPACE_COPY_ON_CREATE = _get_bool_config("CODING_WORKSPACE_COPY_ON_CREATE", True)
CODING_WORKSPACE_COPY_EXCLUDES = _get_config_value("CODING_WORKSPACE_COPY_EXCLUDES", ".git,node_modules,__pycache__,.venv,dist,build")
CODING_WORKSPACE_MAX_SIZE = _get_int_config("CODING_WORKSPACE_MAX_SIZE", 104857600)

WEB_HOST = os.getenv("WEB_HOST", "127.0.0.1")
WEB_PORT = _get_int_config("WEB_PORT", 8020)
# 监听本机地址时只接受本机主机名的请求，挡域名重绑定；带 Origin 的 HTTP 请求还要来自允许的来源。带 DETERMINFLOW_ 前缀，会话终端不会继承。
DETERMINFLOW_LOCAL_HOST_CHECK = _get_bool_config("DETERMINFLOW_LOCAL_HOST_CHECK", True)
DETERMINFLOW_LOCAL_HOST_CHECK_NAMES = [
    name.strip()
    for name in str(_get_config_value("DETERMINFLOW_LOCAL_HOST_CHECK_NAMES", "")).split(",")
    if name.strip()
]
# 是否提供接口调试页 /docs、/redoc 和 /openapi.json。关闭后这些地址返回 404，其他接口不受影响。
DETERMINFLOW_API_DOCS = _get_bool_config("DETERMINFLOW_API_DOCS", False)

# 验收实例可关闭后台调度，避免和自用实例各跑一遍。定义、历史和手动运行仍可用。
CRON_SCHEDULER_ENABLED = _get_bool_config("CRON_SCHEDULER_ENABLED", True)

# 外部 CLI Agent 委托会话运行时：在本机调用使用者自己安装并登录的官方 CLI；默认关闭，需要时显式开启
CLI_AGENT_SESSIONS_ENABLED = _get_bool_config("CLI_AGENT_SESSIONS_ENABLED", False)
CLI_AGENT_IDLE_UNLOAD_SECONDS = _get_int_config("CLI_AGENT_IDLE_UNLOAD_SECONDS", 600)
CLI_BRIDGE_BASE_URL = _get_config_value("CLI_BRIDGE_BASE_URL", f"http://127.0.0.1:{WEB_PORT}")
CLI_SESSIONS_DIR = DATA_DIR / "cli-sessions"


def _terminal_supported() -> bool:
    return (
        (sys.platform == "darwin" or sys.platform.startswith("linux"))
        and os.getenv("DETERMINFLOW_RUNTIME_ROLE", "controller") != "workflow-executor"
    )


TERMINAL_ENABLED = _terminal_supported() and _get_bool_config("TERMINAL_ENABLED", False)


def terminal_enabled() -> bool:
    return TERMINAL_ENABLED and _terminal_supported()


USER_MESSAGE_INJECTION_ENABLED = _get_bool_config(
    "USER_MESSAGE_INJECTION_ENABLED",
    True,
)

def ensure_dirs():
    """确保运行目录存在，并补齐缺失的 Core 内置资源。"""
    DATA_DIR.mkdir(exist_ok=True)
    LOGS_DIR.mkdir(exist_ok=True)
    CONFIG_DIR.mkdir(exist_ok=True)
    SESSIONS_DIR.mkdir(exist_ok=True)
    migration = migrate_legacy_skill_layout(
        SKILL_STORAGE,
        bundled_skills=DEFAULT_RESOURCES_DIR / "skills",
    )
    if migration.backup_directory is not None:
        logger.warning(
            "旧 Skill 平铺目录已迁移；需保留的原文件位于 %s",
            migration.backup_directory,
        )
    RULES_DIR.mkdir(exist_ok=True)
    SCRIPT_LIBRARY_DIR.mkdir(exist_ok=True)
    PLUGINS_DIR.mkdir(exist_ok=True)
    WORKFLOWS_DIR.mkdir(exist_ok=True)
    WORKFLOW_WORKSPACES_DIR.mkdir(exist_ok=True)
    provision_core_skills(BUILTIN_SKILLS_DIR)


# ============================================================
# 配置项元数据定义（用于 API 和前端展示）
# ============================================================

CONFIG_ITEMS: list[dict[str, Any]] = [
    # 多智能体
    {"key": "MAX_SUB_SESSIONS", "label": "最大并发子会话数", "group": "agent", "type": "number", "min": 1, "max": 200},
    {"key": "SUB_AGENT_MAX_ROUNDS", "label": "子智能体最大轮次", "group": "agent", "type": "number", "min": 1, "max": 50},
    {"key": "SESSION_CACHE_MAX_ENTRIES", "label": "历史会话内存缓存数", "group": "agent", "type": "number", "min": 1, "max": 512},
    {"key": "SESSION_HISTORY_MAX_ENTRIES", "label": "历史会话保留数", "group": "agent", "type": "number", "min": 0, "max": 100000},
    # 圆桌。已从设置页去掉的键不再放进这里；ROUNDTABLE_SEAT_MAX_TOOL_ROUNDS 仍由模块变量读取。
    {"key": "ROUNDTABLE_MAX_SEATS", "label": "最大席位数", "group": "roundtable", "type": "number", "min": 2, "max": 20},
    {"key": "ROUNDTABLE_MAX_IDLE_CYCLES", "label": "圆桌主持人最大空闲循环", "group": "roundtable", "type": "number", "min": 10, "max": 200},
    # LangGraph
    {"key": "LANGGRAPH_RECURSION_LIMIT", "label": "单次运行最大步数", "group": "system", "type": "number", "min": 5, "max": 1000},
    {"key": "USER_MESSAGE_INJECTION_ENABLED", "label": "随用户消息附加系统信息", "group": "system", "type": "boolean"},
    # Web 服务（只读）
    {"key": "WEB_HOST", "label": "Web 服务地址", "group": "system", "type": "string", "readonly": True},
    {"key": "WEB_PORT", "label": "Web 服务端口", "group": "system", "type": "number", "readonly": True},
    {"key": "TERMINAL_ENABLED", "label": "会话终端", "group": "system", "type": "boolean", "readonly": True},
    # 编码工具配置
    {"key": "CODING_TOOLS_ENABLED", "label": "启用编码工具", "group": "coding", "type": "boolean"},
    {"key": "CODING_PATH_SANDBOX_ENABLED", "label": "只允许读写工作目录内的文件", "group": "coding", "type": "boolean"},
    {"key": "CODING_WORKSPACE_BASE", "label": "存储位置", "group": "coding", "type": "string"},
    {"key": "CODING_CMD_MODE", "label": "命令审批模式", "group": "coding", "type": "select",
     "options": ["allow_all", "approve_all", "blacklist", "whitelist"],
     "option_labels": {"allow_all": "全部允许", "approve_all": "全部需审批", "blacklist": "黑名单需审批", "whitelist": "白名单免审批"}},
    {"key": "CODING_CMD_BLACKLIST", "label": "需要审批的命令", "group": "coding", "type": "string"},
    {"key": "CODING_CMD_WHITELIST", "label": "免审批的命令", "group": "coding", "type": "string"},
    {"key": "CODING_CMD_TIMEOUT", "label": "命令执行超时", "suffix": "秒", "group": "coding", "type": "number", "min": 5, "max": 300},
    {"key": "CODING_APPROVAL_TIMEOUT", "label": "审批等待超时", "suffix": "秒", "group": "coding", "type": "number", "min": 10, "max": 3600},
    {"key": "CODING_MAX_FILE_SIZE", "label": "单个文件上限", "suffix": "字节", "group": "coding", "type": "number", "min": 1024, "max": 10485760},
    {"key": "CODING_WORKSPACE_COPY_ON_CREATE", "label": "创建子会话时复制主会话工作目录", "group": "coding", "type": "boolean"},
    {"key": "CODING_WORKSPACE_COPY_EXCLUDES", "label": "复制时排除", "group": "coding", "type": "string"},
    {"key": "CODING_WORKSPACE_MAX_SIZE", "label": "工作目录上限", "suffix": "字节", "group": "coding", "type": "number", "min": 1048576, "max": 1073741824},
]

# 配置项 key 到元数据的快速映射
_CONFIG_META = {item["key"]: item for item in CONFIG_ITEMS}


def get_all_config() -> dict[str, Any]:
    """返回所有配置项的当前运行时值。

    Returns:
        {key: value} 的配置字典
    """
    config_module = sys.modules[__name__]
    result = {}
    for item in CONFIG_ITEMS:
        key = item["key"]
        value = terminal_enabled() if key == "TERMINAL_ENABLED" else getattr(config_module, key, None)
        if value is None and not hasattr(config_module, key):
            logger.warning(f"配置项 {key} 在模块中未定义（CONFIG_ITEMS 与模块变量不一致）")
        result[key] = value
    return result


def update_config(updates: dict[str, Any], persist: bool = True) -> dict[str, Any]:
    """更新运行时配置，可选持久化到 .env 文件。

    Args:
        updates: {key: new_value} 需要更新的配置项
        persist: 是否同时写回 .env 文件，默认 True

    Returns:
        更新后的完整配置（脱敏）
    """
    config_module = sys.modules[__name__]
    readonly_keys = {item["key"] for item in CONFIG_ITEMS if item.get("readonly")}
    valid_keys = {item["key"] for item in CONFIG_ITEMS}

    updated_keys = []
    for key, value in updates.items():
        if key not in valid_keys:
            logger.warning(f"忽略未知配置项: {key}")
            continue
        if key in readonly_keys:
            logger.warning(f"忽略只读配置项: {key}")
            continue

        meta = _CONFIG_META[key]
        config_type = meta.get("type", "string")

        # 类型转换
        if config_type == "number":
            value = float(value) if "." in str(value) else int(value)
            # 值域校验
            min_val = meta.get("min")
            max_val = meta.get("max")
            if min_val is not None and value < min_val:
                logger.warning(f"配置项 {key} 值 {value} 低于最小值 {min_val}，已自动修正")
                value = min_val
            if max_val is not None and value > max_val:
                logger.warning(f"配置项 {key} 值 {value} 超过最大值 {max_val}，已自动修正")
                value = max_val
        elif config_type == "boolean":
            if isinstance(value, str):
                value = value.lower() in ("true", "1", "yes")
            else:
                value = bool(value)
        else:
            value = str(value)

        setattr(config_module, key, value)
        updated_keys.append(key)
        logger.info(f"配置已更新: {key} = {value}")

    # 持久化到 config/settings.json
    if persist and updated_keys:
        _persist_settings(updates, updated_keys)

    return get_all_config()


def _persist_settings(updates: dict[str, Any], keys: list[str]):
    """将配置写回 config/settings.json（按分组结构组织）。"""
    # 加载现有文件（保留结构和已有值）
    settings: dict[str, Any] = {}
    if SETTINGS_CONFIG_FILE.exists():
        try:
            with open(SETTINGS_CONFIG_FILE, "r", encoding="utf-8") as f:
                settings = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"读取现有 settings.json 失败，将覆盖重写: {e}")

    # 从 CONFIG_ITEMS 构建 key → group 映射
    key_to_group: dict[str, str | None] = {
        item["key"]: item.get("group") for item in CONFIG_ITEMS
    }

    for key in keys:
        value = updates[key]
        # 布尔值转字符串
        if isinstance(value, bool):
            value = "true" if value else "false"
        # 找到对应的 group
        group = key_to_group.get(key)
        if not group:
            logger.warning(f"配置项 {key} 无 group 定义，跳过持久化")
            continue
        if group not in settings:
            settings[group] = {}
        if not isinstance(settings[group], dict):
            settings[group] = {}
        settings[group][key] = value

    settings.setdefault("version", "1.0")

    tmp_path = SETTINGS_CONFIG_FILE.with_suffix(".tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(settings, f, ensure_ascii=False, indent=2)
        os.replace(str(tmp_path), str(SETTINGS_CONFIG_FILE))
        logger.info(f"settings.json 已更新: {keys}")
    except OSError as e:
        logger.error(f"settings.json 写入失败，配置变更未持久化: {e}")
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
