"""
多供应商模型管理器 - 管理 DeepSeek、MiMo 等供应商的配置

配置存储在 config/models_config.json，API Key 优先从环境变量解析。
"""
import json
import logging
import os
import re
from copy import deepcopy
from pathlib import Path
from threading import Lock
from typing import Optional, Dict, List, Any

from src.cli_agent.launch import normalize_cli_path
from src.environment import get_determinflow_env
from src.core.provider_adapters import (
    build_provider_request,
    get_api_format,
    get_client_base_url,
    get_model_param_schema,
    get_provider_adapter,
    get_reasoning_control,
    normalize_provider_type,
)
from src.core.provider_errors import normalize_provider_error_messages, normalize_upstream_error_messages
from src.resources.config_paths import resource_config_dir
from src.session_runtime.model_resolution import (
    CLI_PROVIDER_TYPE,
    ModelRuntimeConfigurationError,
    validate_cli_name,
    validate_model_runtime_override,
    validate_provider_runtime_config,
)

logger = logging.getLogger(__name__)

# 默认最大上下文 token 数，当模型/供应商未配置 maxContextTokens 时使用。
# 与新增 Provider 和设置页的默认值保持一致。
DEFAULT_MAX_CONTEXT_TOKENS = 256000
_ENV_API_KEY_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def normalize_base_url(base_url: Any) -> str:
    """规范化完整 API Base URL，不猜测或补充版本路径。"""
    return str(base_url or "").strip().rstrip("/")

# Provider 类型定义。provider_id 只标识配置实例，不能作为类型使用。
# thinking/reasoning_effort/temperature/top_p/presence_penalty/thinking_budget 已提升到 Agent 级别（model_params），
# Provider 仅保留与模型能力/行为相关的参数（max_completion_tokens / frequency_penalty）
PROVIDER_SCHEMAS = {
    "deepseek": {
        "provider_type": "deepseek",
        "display_name": "DeepSeek",
        "default_base_url": "https://api.deepseek.com/v1",
        "hyperparams": {
            "max_completion_tokens": {
                "type": "number",
                "min": 1,
                "max": 131072,
                "default": 32768,
                "label": "最大输出Token"
            }
        }
    },
    "mimo": {
        "provider_type": "mimo",
        "display_name": "Xiaomi MiMo",
        "default_base_url": "https://api.xiaomimimo.com/v1",
        "hyperparams": {
            "max_completion_tokens": {
                "type": "number",
                "min": 1,
                "max": 131072,
                "default": 32768,
                "label": "最大输出Token"
            },
            "frequency_penalty": {
                "type": "number",
                "min": -2.0,
                "max": 2.0,
                "default": 0,
                "label": "频率惩罚"
            }
        }
    },
    "qwen": {
        "provider_type": "qwen",
        "display_name": "Qwen / 阿里百炼",
        "default_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "hyperparams": {
            "max_completion_tokens": {
                "type": "number",
                "min": 1,
                "max": 131072,
                "default": 32768,
                "label": "最大输出Token"
            },
            "thinking_budget": {
                "type": "number",
                "min": 1,
                "max": 131072,
                "default": None,
                "label": "思考Token上限"
            }
        }
    },
    "glm": {
        "provider_type": "glm",
        "display_name": "GLM / Z.AI",
        "default_base_url": "https://api.z.ai/api/paas/v4",
        "hyperparams": {
            "max_completion_tokens": {
                "type": "number", "min": 1, "max": 131072,
                "default": 32768, "label": "最大输出Token",
            }
        },
    },
    "minimax": {
        "provider_type": "minimax",
        "display_name": "MiniMax",
        "default_base_url": "https://api.minimax.io/v1",
        "hyperparams": {
            "max_completion_tokens": {
                "type": "number", "min": 1, "max": 131072,
                "default": 32768, "label": "最大输出Token",
            }
        },
    },
    "kimi": {
        "provider_type": "kimi",
        "display_name": "Kimi / Moonshot",
        "default_base_url": "https://api.moonshot.ai/v1",
        "hyperparams": {
            "max_completion_tokens": {
                "type": "number", "min": 1, "max": 131072,
                "default": 32768, "label": "最大输出Token",
            }
        },
    },
    "openai": {
        "provider_type": "openai",
        "display_name": "OpenAI",
        "default_base_url": "https://api.openai.com/v1",
        "hyperparams": {
            "max_completion_tokens": {
                "type": "number",
                "min": 1,
                "max": 131072,
                "default": 32768,
                "label": "最大输出Token"
            }
        }
    },
    "anthropic": {
        "provider_type": "anthropic",
        "display_name": "Anthropic",
        "default_base_url": "https://api.anthropic.com/v1",
        "hyperparams": {
            "max_completion_tokens": {
                "type": "number",
                "min": 1,
                "max": 131072,
                "default": 32768,
                "label": "最大输出Token"
            }
        }
    },
    "cli_agent": {
        "provider_type": "cli_agent",
        "display_name": "CLI Agent（本机订阅）",
        "default_base_url": "",
        "credential": "none",
        "hyperparams": {}
    },
    "openai_compatible": {
        "provider_type": "openai_compatible",
        "display_name": "OpenAI 兼容",
        "default_base_url": "",
        "hyperparams": {
            "max_completion_tokens": {
                "type": "number",
                "min": 1,
                "max": 131072,
                "default": 32768,
                "label": "最大输出Token"
            },
            "frequency_penalty": {
                "type": "number",
                "min": -2.0,
                "max": 2.0,
                "default": 0,
                "label": "频率惩罚"
            }
        }
    }
}

LEGACY_PROVIDER_ID_TYPES = {
    "deepseek": "deepseek",
    "mimo": "mimo",
    "alibaba": "qwen",
    "openai": "openai",
    "anthropic": "anthropic",
}

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_CONFIG_ROOT = Path(
    get_determinflow_env("CONFIG_DIR", str(_PROJECT_ROOT / "config"))
).expanduser().resolve()
_DEFAULT_CONFIG_PATH = str(
    Path(
        get_determinflow_env(
            "MODELS_CONFIG_FILE",
            str(_CONFIG_ROOT / "models_config.json"),
        )
    ).expanduser().resolve()
)
_DEFAULT_CONFIG_TEMPLATE = _PROJECT_ROOT / "config" / "models_config.example.json"
class ModelManager:
    """多供应商模型管理器"""

    def __init__(self, config_path: str = _DEFAULT_CONFIG_PATH):
        self.config_path = Path(config_path)
        self._provider_update_lock = Lock()
        self._agents_config_cache: dict[str, Any] = {
            "mtime": None,
            "model": None,
        }
        self.config = self._load_config()

    def _load_config(self) -> Dict:
        """加载配置文件；缺失时创建不含明文凭据的默认配置。"""
        if self.config_path.exists():
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
            migrated_api_keys = self._migrate_legacy_api_key_fields()
            migrated_provider_types = self._migrate_provider_types()
            normalized_base_urls = self._normalize_provider_base_urls()
            removed_placeholders = self._remove_unconfirmed_default_providers()
            if (
                migrated_api_keys
                or migrated_provider_types
                or normalized_base_urls
                or removed_placeholders
            ):
                try:
                    self.save()
                except OSError:
                    logger.warning(
                        "模型配置只读，迁移和规范化仅在内存中生效: %s",
                        self.config_path,
                    )
            return self.config

        return self._create_default_config()

    def _remove_unconfirmed_default_providers(self) -> bool:
        """Remove the exact old DeepSeek placeholder unless its env key is active."""
        providers = self.config.get("providers", {})
        if not isinstance(providers, dict):
            return False
        provider = providers.get("deepseek")
        if not isinstance(provider, dict):
            return False
        allowed_keys = {
            "api_key",
            "base_url",
            "category",
            "hyperparameter_values",
            "maxContextTokens",
            "models",
            "name",
            "provider_type",
        }
        if set(provider) - allowed_keys:
            return False
        if provider.get("api_key") != "${DEEPSEEK_API_KEY}":
            return False
        if os.getenv("DEEPSEEK_API_KEY", "").strip():
            return False
        if provider.get("base_url") not in {
            "https://api.deepseek.com",
            "https://api.deepseek.com/v1",
        }:
            return False
        if provider.get("models") != ["deepseek-v4-flash", "deepseek-v4-pro"]:
            return False
        if provider.get("name") not in {None, "DeepSeek"}:
            return False
        if provider.get("provider_type") != "deepseek":
            return False
        if provider.get("category") not in {None, "ds", "deepseek"}:
            return False
        if provider.get("maxContextTokens") not in {None, 128000}:
            return False
        hyperparameters = provider.get("hyperparameter_values", {})
        if hyperparameters not in ({}, {"max_completion_tokens": 32768}):
            return False
        del providers["deepseek"]
        logger.info("已移除未确认的旧版 DeepSeek 默认占位 Provider")
        return True

    def _infer_provider_type(
        self,
        provider_id: str,
        provider: Dict | None = None,
    ) -> str:
        config = provider or {}
        explicit_type = normalize_provider_type(config.get("provider_type"))
        if explicit_type:
            return explicit_type
        legacy_category = normalize_provider_type(config.get("category"))
        if legacy_category:
            return legacy_category
        legacy_type = LEGACY_PROVIDER_ID_TYPES.get(provider_id)
        if legacy_type:
            return legacy_type
        if config.get("api_format") == "anthropic":
            return "anthropic"
        return "openai_compatible"

    def _migrate_provider_types(self) -> bool:
        """Persist an explicit Provider type without removing legacy fields."""
        changed = False
        providers = self.config.get("providers", {})
        if not isinstance(providers, dict):
            return False
        for provider_id, provider in providers.items():
            if not isinstance(provider, dict):
                continue
            provider_type = self._infer_provider_type(provider_id, provider)
            if provider.get("provider_type") != provider_type:
                provider["provider_type"] = provider_type
                changed = True
        return changed

    def _normalize_provider_base_urls(self) -> bool:
        """移除已保存 Base URL 的空白和末尾斜杠。"""
        changed = False
        providers = self.config.get("providers", {})
        if not isinstance(providers, dict):
            return False
        for provider in providers.values():
            if not isinstance(provider, dict) or "base_url" not in provider:
                continue
            normalized = normalize_base_url(provider.get("base_url"))
            if normalized != provider.get("base_url"):
                provider["base_url"] = normalized
                changed = True
        return changed

    def _migrate_legacy_api_key_fields(self) -> bool:
        """把旧 api_key_env 合并进 api_key 的 ${ENV_VAR} 表达式。"""
        changed = False
        providers = self.config.get("providers", {})
        if not isinstance(providers, dict):
            return False
        for provider in providers.values():
            if not isinstance(provider, dict) or "api_key_env" not in provider:
                continue
            env_name = provider.pop("api_key_env")
            if not provider.get("api_key") and isinstance(env_name, str) and env_name:
                provider["api_key"] = f"${{{env_name}}}"
            changed = True
        return changed

    def _create_default_config(self) -> Dict:
        """从版本化模板创建本地模型配置。"""
        with _DEFAULT_CONFIG_TEMPLATE.open("r", encoding="utf-8") as handle:
            self.config = json.load(handle)
        self.save()
        return self.config

    def save(self, *, config: Dict | None = None):
        """保存配置到 JSON 文件（原子写入：tmp + os.replace）"""
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.config_path.with_suffix('.json.tmp')
        try:
            with open(tmp_path, 'w', encoding='utf-8') as f:
                json.dump(self.config if config is None else config, f, indent=2, ensure_ascii=False)
            os.replace(str(tmp_path), str(self.config_path))
        except (IOError, OSError) as e:
            logger.error(f"保存模型配置失败: {self.config_path} | {e}")
            # 清理残留临时文件
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def get_provider(self, provider_id: str) -> Optional[Dict]:
        """获取供应商配置"""
        provider = self.config.get("providers", {}).get(provider_id)
        if provider is None:
            return None
        resolved = dict(provider)
        configured_key = resolved.get("api_key", "")
        if isinstance(configured_key, str):
            match = _ENV_API_KEY_PATTERN.fullmatch(configured_key)
            if match:
                resolved["api_key"] = os.getenv(match.group(1), "")
            elif configured_key.startswith("${") and configured_key.endswith("}"):
                logger.warning(
                    "Provider %s 的 api_key 环境变量表达式无效",
                    provider_id,
                )
                resolved["api_key"] = ""
        else:
            resolved["api_key"] = ""
        return resolved

    def get_all_providers(self) -> Dict:
        """获取所有供应商"""
        return self.config.get("providers", {})

    # 允许通过 update_provider 修改的字段白名单
    _PROVIDER_UPDATE_KEYS = frozenset({
        "name", "display_name", "base_url", "api_key", "models", "models_config",
        "maxContextTokens", "provider_type",
        "hyperparameter_values", "managed_by", "error_messages",
        "upstream_error_messages",
        "cli", "cli_path",
    })

    def update_provider(self, provider_id: str, updates: Dict):
        """更新供应商配置（仅允许白名单字段）"""
        filtered = {k: v for k, v in updates.items() if k in self._PROVIDER_UPDATE_KEYS}
        if "provider_type" in filtered:
            filtered["provider_type"] = self._require_provider_type(
                filtered["provider_type"]
            )
        if "base_url" in filtered:
            filtered["base_url"] = normalize_base_url(filtered["base_url"])
        if "managed_by" in filtered:
            filtered["managed_by"] = self._require_managed_by(
                filtered["managed_by"]
            )
        if "error_messages" in filtered:
            filtered["error_messages"] = normalize_provider_error_messages(
                filtered["error_messages"]
            )
        if "upstream_error_messages" in filtered:
            filtered["upstream_error_messages"] = normalize_upstream_error_messages(
                filtered["upstream_error_messages"]
            )
        ignored = set(updates) - self._PROVIDER_UPDATE_KEYS
        if ignored:
            logger.warning(f"update_provider 忽略非白名单字段: {ignored} | provider={provider_id}")
        with self._provider_update_lock:
            if provider_id not in self.config["providers"]:
                raise ValueError(f"Provider {provider_id} not found")
            candidate = deepcopy(self.config)
            provider = candidate["providers"][provider_id]
            if (
                "cli" in filtered
                and self._infer_provider_type(provider_id, provider) == CLI_PROVIDER_TYPE
                and not validate_cli_name(filtered["cli"])
            ):
                raise ValueError("CLI 供应商的 cli 不能为空")
            provider.update(filtered)
            provider_type = self._infer_provider_type(provider_id, provider)
            if "cli_path" in filtered:
                path = normalize_cli_path(filtered["cli_path"])
                if path and provider_type != CLI_PROVIDER_TYPE:
                    raise ValueError("仅 CLI 供应商可配置 cli_path")
                if path:
                    provider["cli_path"] = path
                else:
                    provider.pop("cli_path", None)
            validate_provider_runtime_config(provider_type, provider)
            self.save(config=candidate)
            self.config = candidate

    def add_provider(self, provider_id: str, config: Dict):
        """添加新供应商"""
        with self._provider_update_lock:
            providers = self.config["providers"]
            folded_id = provider_id.casefold()
            if any(existing.casefold() == folded_id for existing in providers):
                raise ValueError(f"Provider {provider_id} already exists")
            config = dict(config)
            if "base_url" in config:
                config["base_url"] = normalize_base_url(config["base_url"])
            requested_type = config.get("provider_type")
            if requested_type is not None:
                config["provider_type"] = self._require_provider_type(requested_type)
            else:
                config["provider_type"] = self._infer_provider_type(provider_id, config)
            validate_provider_runtime_config(config["provider_type"], config)
            if "managed_by" in config:
                config["managed_by"] = self._require_managed_by(config["managed_by"])
            if "error_messages" in config:
                config["error_messages"] = normalize_provider_error_messages(
                    config["error_messages"]
                )
            if "upstream_error_messages" in config:
                config["upstream_error_messages"] = normalize_upstream_error_messages(
                    config["upstream_error_messages"]
                )
            candidate = {**self.config, "providers": {**providers, provider_id: config}}
            self.save(config=candidate)
            self.config = candidate

    @staticmethod
    def _require_provider_type(provider_type: Any) -> str:
        normalized = normalize_provider_type(provider_type)
        if normalized is None:
            raise ValueError(f"Unsupported provider_type: {provider_type}")
        return normalized

    @staticmethod
    def _require_managed_by(managed_by: Any) -> str:
        owner = str(managed_by or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", owner):
            raise ValueError(f"Invalid managed_by: {managed_by}")
        return owner

    def move_provider_to_front(self, provider_id: str) -> None:
        """将供应商移动到首位；首个供应商的首个模型是 Main 自动模型。"""
        providers = self.config.get("providers", {})
        if provider_id not in providers:
            raise ValueError(f"Provider {provider_id} not found")
        self.config["providers"] = {
            provider_id: providers[provider_id],
            **{key: value for key, value in providers.items() if key != provider_id},
        }
        self.save()

    def delete_provider(self, provider_id: str):
        """删除供应商"""
        if provider_id in self.config["providers"]:
            del self.config["providers"][provider_id]
            self.save()

    def get_all_models(self) -> List[str]:
        """返回所有模型标识 provider_id:model_name"""
        models = []
        for pid, pconfig in self.config.get("providers", {}).items():
            if not isinstance(pconfig, dict):
                continue
            provider_type = self._infer_provider_type(pid, pconfig)
            for model in pconfig.get("models", []):
                try:
                    validate_model_runtime_override(provider_type, self._model_config_entry(pconfig, model))
                    if provider_type == CLI_PROVIDER_TYPE:
                        validate_cli_name(pconfig.get("cli"))
                except ModelRuntimeConfigurationError:
                    continue
                models.append(f"{pid}:{model}")
        return models

    def get_native_models(self) -> List[str]:
        """返回可作为原生模型客户端的模型标识，排除 cli_agent Provider。"""
        providers = self.config.get("providers", {})
        cli_providers = {
            pid for pid, provider in providers.items()
            if isinstance(provider, dict) and self._infer_provider_type(pid, provider) == CLI_PROVIDER_TYPE
        }
        return [model for model in self.get_all_models() if model.split(":", 1)[0] not in cli_providers]

    def get_models_for_provider(self, provider_id: str) -> List[str]:
        """返回指定供应商的模型列表"""
        provider = self.get_provider(provider_id)
        if provider:
            return provider.get("models", [])
        return []

    def get_default_model(self) -> str | None:
        """返回默认模型标识（从 agents_config.json 的 main agent 定义读取，带 mtime 缓存）"""
        config_dir = Path(get_determinflow_env("CONFIG_DIR", str(_PROJECT_ROOT / "config"))).expanduser().resolve()
        agents_config_path = resource_config_dir(config_dir) / "agents_config.json"
        try:
            if agents_config_path.exists():
                st = agents_config_path.stat()
                if st.st_mtime != self._agents_config_cache["mtime"]:
                    with open(agents_config_path, 'r', encoding='utf-8') as f:
                        agents_config = json.load(f)
                    main_agent = agents_config.get("agents", {}).get("main", {})
                    self._agents_config_cache["mtime"] = st.st_mtime
                    self._agents_config_cache["model"] = main_agent.get("model")
                cached = self._agents_config_cache["model"]
                if cached and cached in self.get_native_models():
                    return cached
        except (json.JSONDecodeError, OSError, KeyError) as e:
            logger.warning(f"读取 agents_config.json 获取默认模型失败: {e}")

        # Fallback: 返回第一个可用的原生模型；CLI 委托运行时的模型不能作为隐式默认
        models = self.get_native_models()
        if models:
            logger.warning(f"未找到 agents_config.json main agent 的 model 配置，回退到: {models[0]}")
            return models[0]

        logger.warning("没有任何模型可用；服务可启动，但发送消息前需要配置供应商")
        return None

    def get_default_params(self) -> Dict:
        """获取全局默认模型参数"""
        defaults = self.config.get("default_params", {})
        return {
            "thinking_enabled": defaults.get("thinking_enabled", True),
            "reasoning_effort": defaults.get("reasoning_effort", "high"),
            "temperature": defaults.get("temperature", 0.7),
            "top_p": defaults.get("top_p", 1.0),
            "presence_penalty": defaults.get("presence_penalty", 0.0),
            "thinking_budget": defaults.get("thinking_budget"),  # None = 不限制
            "response_format": defaults.get("response_format"),  # {"type": "json_object"} or null
        }

    def get_retry_config(self) -> dict:
        """获取 LLM 调用重试配置"""
        retry = self.config.get("retry", {})
        return {
            "max_retries": retry.get("max_retries", 3),
            "delays": retry.get("delays", [5, 15, 30]),
            "budget_seconds": retry.get("budget_seconds", 900),
            "initial_delay": retry.get("initial_delay", 1),
            "max_delay": retry.get("max_delay", 30),
            "jitter": retry.get("jitter", 0.2),
            "stream_interrupt_limit": retry.get("stream_interrupt_limit", 5),
        }

    def get_provider_type(self, provider_id: str) -> str:
        """Resolve request behavior from Provider configuration, not its ID."""
        provider = self.get_provider(provider_id)
        return self._infer_provider_type(provider_id, provider)

    def get_model_provider_type(self, provider_id: str, model_name: str) -> str:
        """Resolve a model-specific Adapter while keeping Provider identity."""
        provider = self.get_provider(provider_id)
        if provider is None:
            raise ValueError(f"Provider {provider_id} not found")

        fallback_type = self._infer_provider_type(provider_id, provider)
        models_config = provider.get("models_config", {})
        model_config = (
            models_config.get(model_name, {})
            if isinstance(models_config, dict)
            else {}
        )
        validate_model_runtime_override(fallback_type, model_config)
        if fallback_type == CLI_PROVIDER_TYPE:
            validate_cli_name(provider.get("cli"))
        if not isinstance(model_config, dict):
            return fallback_type
        model_provider_type = model_config.get("provider_type")
        if model_provider_type is None:
            return fallback_type
        return self._require_provider_type(model_provider_type)

    def resolve_provider_type(
        self,
        provider_id: str,
        provider_type: str | None = None,
    ) -> str:
        """Resolve an explicit type for unsaved Providers or an existing instance."""
        if provider_type is not None:
            return self._require_provider_type(provider_type)
        return self.get_provider_type(provider_id)

    def get_provider_category(self, provider_id: str) -> str:
        """Compatibility alias for callers using the old category name."""
        return self.get_provider_type(provider_id)

    def get_category_params_config(self, provider_id: str) -> dict | None:
        """获取 Provider Adapter 声明（保留旧方法名以兼容内部调用）。"""
        return get_provider_adapter(self.get_provider_type(provider_id))

    def build_extra_body(self, provider_id: str, model_params: Dict | None = None) -> Dict:
        """构建 OpenAI-compatible Provider 的 extra_body。"""
        params = model_params or self.get_default_params()
        provider_type = self.get_provider_type(provider_id)
        provider = self._provider_for_adapter(
            provider_type, self.get_provider(provider_id) or {}
        )
        request = build_provider_request(
            provider_type, params, provider
        )
        return request.get("extra_body", {})

    def build_provider_request(
        self,
        provider_id: str,
        model_params: Dict,
        provider_config: Dict | None = None,
        model_name: str | None = None,
    ) -> Dict:
        """让所选 Provider Adapter 领取并映射支持的 model_params。"""
        provider_type = (
            self.get_model_provider_type(provider_id, model_name)
            if model_name
            else self.get_provider_type(provider_id)
        )
        provider = self._provider_for_adapter(
            provider_type,
            provider_config or self.get_provider(provider_id) or {},
        )
        return build_provider_request(
            provider_type,
            model_params,
            provider,
        )

    def _provider_for_adapter(
        self,
        provider_type: str,
        provider: Dict,
    ) -> Dict:
        """Hide stale Provider hyperparameters not claimed by the active type."""
        filtered = dict(provider)
        schema = self.get_provider_schema(provider_type) or {}
        allowed = set(schema.get("hyperparams", {}))
        hyperparams = provider.get("hyperparameter_values", {})
        filtered["hyperparameter_values"] = (
            {
                key: value
                for key, value in hyperparams.items()
                if key in allowed
            }
            if isinstance(hyperparams, dict)
            else {}
        )
        return filtered

    def get_provider_api_format(
        self,
        provider_id: str,
        model_name: str | None = None,
    ) -> str:
        """Return the SDK protocol derived from the configured Provider type."""
        provider_type = (
            self.get_model_provider_type(provider_id, model_name)
            if model_name
            else self.get_provider_type(provider_id)
        )
        return get_api_format(provider_type)

    def get_provider_client_base_url(
        self,
        provider_id: str,
        base_url: str,
        model_name: str | None = None,
    ) -> str:
        """返回所选 Provider SDK 需要的 Base URL。"""
        provider_type = (
            self.get_model_provider_type(provider_id, model_name)
            if model_name
            else self.get_provider_type(provider_id)
        )
        return get_client_base_url(provider_type, base_url)

    def get_provider_schema(self, provider_id_or_type: str) -> Optional[Dict]:
        """Return the schema for a Provider instance or canonical type."""
        providers = self.config.get("providers", {})
        if provider_id_or_type in providers:
            provider_type = self.get_provider_type(provider_id_or_type)
        else:
            provider_type = (
                normalize_provider_type(provider_id_or_type)
                or LEGACY_PROVIDER_ID_TYPES.get(provider_id_or_type)
            )
        raw_schema = PROVIDER_SCHEMAS.get(provider_type or "")
        if raw_schema is None:
            return None
        schema = deepcopy(raw_schema)
        model_params = get_model_param_schema(provider_type)
        schema["api_format"] = get_api_format(provider_type)
        schema["model_params"] = model_params
        schema["reasoning_control"] = get_reasoning_control(provider_type)
        schema["reasoning_efforts"] = list(
            model_params.get("reasoning_effort", {}).get("options", [])
        )
        return schema

    def get_all_schemas(self) -> Dict:
        """获取供应商模板 Schema（供前端新增表单）。

        cli_agent 没有凭据与 Base URL 表单，在模型选择区的 CLI 分组确认前不作为
        模板列出；实例仍可经配置文件或 API 创建，按名查询 Schema 不受影响。
        """
        return {
            provider_id: self.get_provider_schema(provider_id)
            for provider_id in PROVIDER_SCHEMAS
            if provider_id != "cli_agent"
        }

    def get_provider_capabilities(self, provider_id: str) -> Dict:
        """返回 UI 可动态读取的供应商能力。"""
        provider_type = self.get_provider_type(provider_id)
        model_params = get_model_param_schema(provider_type)
        return {
            "provider_type": provider_type,
            "reasoning_control": get_reasoning_control(provider_type),
            "reasoning_efforts": list(
                model_params.get("reasoning_effort", {}).get("options", [])
            ),
            "model_params": model_params,
        }

    def _model_config_entry(self, provider: Dict | None, model_name: str) -> Dict:
        if not isinstance(provider, dict):
            return {}
        models_config = provider.get("models_config", {})
        if not isinstance(models_config, dict):
            return {}
        model_config = models_config.get(model_name, {})
        return model_config if isinstance(model_config, dict) else {}

    def _accepts_image_input(self, model_config: Dict) -> bool:
        # 没写就算支持，只有明确写 false 才不送图。
        return model_config.get("supports_image_input") is not False

    def get_model_capabilities(self, model_override: str) -> Dict:
        """Return parameter fields claimed by the selected model Adapter."""
        if ":" not in model_override:
            raise ValueError("model must use provider_id:model_name")
        provider_id, model_name = model_override.split(":", 1)
        provider_type = self.get_model_provider_type(provider_id, model_name)
        model_params = get_model_param_schema(provider_type)
        provider = self.get_provider(provider_id)
        return {
            "provider_type": provider_type,
            "reasoning_control": get_reasoning_control(provider_type),
            "reasoning_efforts": list(
                model_params.get("reasoning_effort", {}).get("options", [])
            ),
            "model_params": model_params,
            "supports_image_input": self._accepts_image_input(
                self._model_config_entry(provider, model_name)
            ),
        }

    def get_max_context_tokens(self, model_override: str | None = None) -> int:
        """获取模型的最大上下文token数

        Args:
            model_override: 模型覆盖，格式 "provider_id:model_name"

        Returns:
            模型的最大上下文token数，未配置时返回 DEFAULT_MAX_CONTEXT_TOKENS
        """
        if model_override and ":" in model_override:
            provider_id, model_name = model_override.split(":", 1)
            provider = self.get_provider(provider_id)
            if provider:
                # 检查模型级别的maxContextTokens
                models_config = provider.get("models_config", {})
                if model_name in models_config:
                    return models_config[model_name].get("maxContextTokens", DEFAULT_MAX_CONTEXT_TOKENS)
                # 检查供应商级别的maxContextTokens
                if "maxContextTokens" in provider:
                    return provider["maxContextTokens"]

        # 使用默认模型的供应商配置
        default_model = self.get_default_model()
        if default_model and ":" in default_model:
            default_provider_id = default_model.split(":", 1)[0]
            default_provider = self.get_provider(default_provider_id)
            if default_provider and "maxContextTokens" in default_provider:
                return default_provider["maxContextTokens"]

        # 返回默认值
        return DEFAULT_MAX_CONTEXT_TOKENS

    def get_model_info(self, model_override: str | None = None) -> Dict:
        """获取模型的完整信息

        Args:
            model_override: 模型覆盖，格式 "provider_id:model_name"

        Returns:
            包含模型信息的字典
        """
        if model_override and ":" in model_override:
            provider_id, model_name = model_override.split(":", 1)
            provider = self.get_provider(provider_id)
            if provider:
                model_config = self._model_config_entry(provider, model_name)
                return {
                    "provider_id": provider_id,
                    "model_name": model_name,
                    "maxContextTokens": model_config.get("maxContextTokens",
                                                        provider.get("maxContextTokens", DEFAULT_MAX_CONTEXT_TOKENS)),
                    "provider_name": provider.get("name", ""),
                    "provider_type": self.get_model_provider_type(
                        provider_id, model_name
                    ),
                    "supports_image_input": self._accepts_image_input(model_config),
                }

        # 使用默认模型
        default_model = self.get_default_model()
        if default_model and ":" in default_model:
            return self.get_model_info(default_model)

        return {
            "provider_id": "",
            "model_name": "",
            "maxContextTokens": DEFAULT_MAX_CONTEXT_TOKENS,
            "provider_name": "",
            "supports_image_input": True,
        }


# 全局实例
_model_manager: Optional[ModelManager] = None


def get_model_manager() -> ModelManager:
    """获取全局 ModelManager 实例"""
    global _model_manager
    if _model_manager is None:
        _model_manager = ModelManager()
    return _model_manager
