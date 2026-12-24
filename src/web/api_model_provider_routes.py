"""模型供应商和压缩配置路由，从 api_routes 原样搬出。"""

import logging
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from src.agent.session_access import access_session
from src.core.model_manager import DEFAULT_MAX_CONTEXT_TOKENS

from .api_route_support import (
    _get_runtime_registry,
    _get_session_manager,
    web_principal,
)

from .api_router import router

logger = logging.getLogger("src.web.api_routes")

# ============ 模型供应商 API ============

class UpdateModelProviderRequest(BaseModel):
    cli: str | None = None
    cli_path: str | None = None
    name: str | None = None
    provider_type: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    models: list[str] | None = None
    maxContextTokens: int | None = None
    models_config: dict[str, Any] | None = None
    hyperparameter_values: dict[str, Any] | None = None
    error_messages: dict[str, str] | None = None
    upstream_error_messages: dict[str, str] | None = None
    managed_by: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$",
    )


class AddModelProviderRequest(BaseModel):
    provider_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    provider_type: str | None = None
    name: str
    base_url: str | None = None
    cli: str | None = None
    cli_path: str | None = None
    api_key: str = ""
    models: list[str] = Field(default_factory=list)
    maxContextTokens: int = DEFAULT_MAX_CONTEXT_TOKENS
    models_config: dict[str, Any] = Field(default_factory=dict)
    hyperparameter_values: dict[str, Any] = Field(default_factory=dict)
    error_messages: dict[str, str] | None = None
    upstream_error_messages: dict[str, str] | None = None
    managed_by: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$",
    )


class DiscoverProviderModelsRequest(BaseModel):
    provider_id: str
    provider_type: str | None = None
    base_url: str | None = None
    api_key: str | None = None


class ProbeProviderModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    model: str = Field(min_length=3, max_length=512)
    model_params: dict[str, Any] | None = None


class CliProviderStatusRequest(BaseModel):
    cli_path: str | None = None
    include_models: bool = False


class ValidateModelConfigurationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    model: str = Field(min_length=3, max_length=512)
    model_params: dict[str, Any] = Field(default_factory=dict)


_PROVIDER_OWNER_HEADER = "x-determinflow-provider-owner"


def _active_provider_owner(request: Request, provider: dict[str, Any]) -> str | None:
    owner = str(provider.get("managed_by") or "").strip()
    extension_manager = getattr(request.app.state, "extension_manager", None)
    if not owner or extension_manager is None:
        return None
    try:
        return owner if extension_manager.is_enabled(owner) else None
    except (AttributeError, KeyError, TypeError):
        return None


def _require_provider_write_access(
    request: Request,
    provider: dict[str, Any],
) -> None:
    owner = _active_provider_owner(request, provider)
    if owner and request.headers.get(_PROVIDER_OWNER_HEADER) != owner:
        raise HTTPException(status_code=403, detail="该供应商由已启用的插件管理")


@router.get("/model-providers")
async def get_model_providers(request: Request):
    """获取所有模型供应商配置（api_key 脱敏）"""
    from src.core.model_manager import get_model_manager
    
    model_manager = get_model_manager()
    providers = model_manager.get_all_providers()
    
    # 脱敏处理
    masked_providers = {}
    for pid, pconfig in providers.items():
        masked = dict(pconfig)
        resolved = model_manager.get_provider(pid) or {}
        masked["api_key"] = "***" if resolved.get("api_key") else ""
        masked["capabilities"] = model_manager.get_provider_capabilities(pid)
        masked["is_managed"] = _active_provider_owner(request, pconfig) is not None
        masked_providers[pid] = masked

    default_model = model_manager.get_default_model()
    default_provider = default_model.split(":", 1)[0] if default_model else None
    
    return {
        "providers": masked_providers,
        "default_provider": default_provider,
        "default_model": default_model,
    }


@router.put("/model-providers/{provider_id}")
async def update_model_provider(
    provider_id: str,
    body: UpdateModelProviderRequest,
    request: Request,
):
    """更新模型供应商配置"""
    from src.core.model_manager import get_model_manager
    
    model_manager = get_model_manager()
    configured = model_manager.get_provider(provider_id)
    if configured is None:
        raise HTTPException(status_code=404, detail=f"Provider {provider_id} not found")
    _require_provider_write_access(request, configured)
    
    try:
        updates = body.model_dump(exclude_unset=True)
        requested_owner = updates.get("managed_by")
        if requested_owner and (
            request.headers.get(_PROVIDER_OWNER_HEADER) != requested_owner
            or _active_provider_owner(
                request,
                {"managed_by": requested_owner},
            ) is None
        ):
            raise HTTPException(
                status_code=403,
                detail="只有已启用的所属插件可以接管供应商",
            )
        # 脱敏值或空输入表示保持现有配置；新值会替换环境变量引用或旧 Key。
        if updates.get("api_key") in {"", "***"}:
            del updates["api_key"]
            logger.info(f"保持现有 api_key 配置 | provider={provider_id}")
        model_manager.update_provider(provider_id, updates)
        return {"success": True, "message": f"供应商 {provider_id} 已更新"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/model-providers")
async def add_model_provider(body: AddModelProviderRequest, request: Request):
    """添加新模型供应商"""
    from src.core.model_manager import get_model_manager
    
    model_manager = get_model_manager()
    
    if (
        body.managed_by
        and (
            request.headers.get(_PROVIDER_OWNER_HEADER) != body.managed_by
            or _active_provider_owner(
                request,
                {"managed_by": body.managed_by},
            ) is None
        )
    ):
        raise HTTPException(status_code=403, detail="只有所属插件可以创建托管供应商")

    from src.cli_agent.launch import normalize_cli_path
    from src.core.provider_adapters import normalize_provider_type
    from src.session_runtime.model_resolution import CLI_PROVIDER_TYPE, validate_cli_name

    try:
        provider_type = normalize_provider_type(body.provider_type)
        cli_path = normalize_cli_path(body.cli_path)
        cli = body.cli
        if provider_type == CLI_PROVIDER_TYPE:
            cli = validate_cli_name(cli)
            registry = _get_runtime_registry(request)
            kind = f"cli_{cli}"
            entry = registry.get(kind) if cli else None
            if entry is None or entry.declaration.cli != cli or registry.unavailable_reason(kind):
                raise ValueError("请选择当前可用的 CLI 运行时")
        else:
            if cli_path:
                raise ValueError("仅 CLI 供应商可配置 cli_path")
            if body.base_url is None:
                raise HTTPException(status_code=422, detail="base_url 为必填项")
        provider_config = {
            "provider_type": body.provider_type,
            "name": body.name,
            "base_url": body.base_url,
            **({"cli": cli} if cli is not None else {}),
            **({"cli_path": cli_path} if cli_path else {}),
            "api_key": body.api_key,
            "models": body.models,
            "maxContextTokens": body.maxContextTokens,
            "models_config": body.models_config,
            "hyperparameter_values": body.hyperparameter_values,
            **({"managed_by": body.managed_by} if body.managed_by else {}),
        }
        if body.error_messages is not None:
            provider_config["error_messages"] = body.error_messages
        if body.upstream_error_messages is not None:
            provider_config["upstream_error_messages"] = body.upstream_error_messages
        model_manager.add_provider(body.provider_id, provider_config)
        return {"success": True, "message": f"供应商 {body.provider_id} 已添加"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/model-providers/{provider_id}/cli-status")
async def get_cli_provider_status(
    provider_id: str, request: Request, body: CliProviderStatusRequest | None = None,
):
    """检查 CLI 供应商，草稿路径仅在本次请求生效。"""
    from src.cli_agent.launch import normalize_cli_path
    from src.cli_agent.provider_status import inspect_cli_provider
    from src.core.model_manager import get_model_manager
    from src.core.provider_adapters import normalize_provider_type
    from src.session_runtime.features import cli_environment_reason
    from src.session_runtime.model_resolution import CLI_PROVIDER_TYPE

    provider = get_model_manager().get_provider(provider_id)
    if provider is None:
        raise HTTPException(status_code=404, detail=f"Provider {provider_id} not found")
    if normalize_provider_type(provider.get("provider_type")) != CLI_PROVIDER_TYPE:
        raise HTTPException(status_code=400, detail="该供应商不是 CLI 供应商")
    reason = cli_environment_reason()
    if reason:
        raise HTTPException(
            status_code=422, detail={"code": "cli_runtime_not_eligible", "message": reason},
        )
    body = body or CliProviderStatusRequest()
    try:
        cli_path = None if body.cli_path is None else normalize_cli_path(body.cli_path)
    except ValueError as error:
        raise HTTPException(
            status_code=422, detail={"code": "invalid_cli_path", "message": str(error)},
        ) from error
    return await inspect_cli_provider(
        provider_id, provider, cli_path=cli_path, include_models=body.include_models,
        registry=_get_runtime_registry(request),
    )


@router.post("/model-providers/models/discover")
async def discover_provider_models(body: DiscoverProviderModelsRequest):
    """按 Provider 声明的 API 格式从 /models 拉取模型列表。"""
    from src.core.model_manager import PROVIDER_SCHEMAS, get_model_manager, normalize_base_url

    model_manager = get_model_manager()
    configured = model_manager.get_provider(body.provider_id) or {}
    try:
        provider_type = model_manager.resolve_provider_type(
            body.provider_id,
            body.provider_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    schema = model_manager.get_provider_schema(provider_type) or {}
    base_url = normalize_base_url(
        body.base_url
        or configured.get("base_url")
        or schema.get("default_base_url")
    )
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise HTTPException(status_code=400, detail="API 地址必须是有效的 http(s) URL")

    submitted_key = (body.api_key or "").strip()
    api_key = submitted_key
    if submitted_key in {"", "***"}:
        api_key = configured.get("api_key", "")
        if api_key:
            saved_schema = PROVIDER_SCHEMAS.get(configured.get("provider_type"), {})
            saved_base_url = normalize_base_url(
                configured.get("base_url") or saved_schema.get("default_base_url")
            )
            if base_url != saved_base_url:
                raise HTTPException(status_code=400, detail="更换 API 地址时需要提供新的 API Key")
    api_format = schema.get("api_format", "openai")
    if api_format == "anthropic":
        headers = {
            "anthropic-version": "2023-06-01",
            **({"x-api-key": api_key} if api_key else {}),
        }
    else:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    models_url = f"{base_url}/models"
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=False) as client:
            response = await client.get(models_url, headers=headers)
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"无法连接供应商模型接口: {exc.__class__.__name__}",
        ) from exc

    if response.status_code in {401, 403}:
        raise HTTPException(status_code=400, detail="API Key 无效或无权读取模型列表")
    if response.status_code >= 400:
        raise HTTPException(
            status_code=502,
            detail=f"供应商模型接口返回 HTTP {response.status_code}",
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="供应商模型接口未返回 JSON") from exc

    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise HTTPException(status_code=502, detail="供应商模型接口缺少 data 列表")
    models = list(dict.fromkeys(
        str(item.get("id", "")).strip()
        for item in data
        if isinstance(item, dict) and str(item.get("id", "")).strip()
    ))
    return {"models": models}


@router.post("/model-providers/models/probe")
async def probe_provider_model(body: ProbeProviderModelRequest, request: Request):
    """使用 Core 已保存的 Provider 配置发起一次最小真实推理。"""
    from src.core.model_probe import ModelProbeError, probe_configured_model

    try:
        return await probe_configured_model(
            body.model, model_params=body.model_params, runtime_registry=_get_runtime_registry(request),
        )
    except ModelProbeError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
        ) from exc


@router.post("/model-providers/models/validate")
async def validate_provider_model(body: ValidateModelConfigurationRequest):
    """静态校验所选模型参数，不发起推理或探测上游。"""
    from src.core.model_configuration import validate_model_configuration

    try:
        return validate_model_configuration(body.model, body.model_params)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/model-providers/{provider_id}")
async def delete_model_provider(provider_id: str, request: Request):
    """删除模型供应商"""
    from src.core.model_manager import get_model_manager
    
    model_manager = get_model_manager()
    configured = model_manager.get_provider(provider_id)
    if configured is None:
        raise HTTPException(status_code=404, detail=f"Provider {provider_id} not found")
    _require_provider_write_access(request, configured)
    model_manager.delete_provider(provider_id)
    return {"success": True, "message": f"供应商 {provider_id} 已删除"}


@router.get("/model-providers/schemas")
async def get_provider_schemas():
    """获取供应商超参数 schema（供前端渲染表单）"""
    from src.core.model_manager import get_model_manager
    
    model_manager = get_model_manager()
    return {"schemas": model_manager.get_all_schemas()}


@router.put("/model-providers/{provider_id}/priority")
async def prioritize_model_provider(provider_id: str, request: Request):
    """将供应商移到首位，作为 Main 自动模型来源。"""
    from src.core.model_manager import get_model_manager

    model_manager = get_model_manager()
    configured = model_manager.get_provider(provider_id)
    if configured is None:
        raise HTTPException(status_code=404, detail=f"Provider {provider_id} not found")
    _require_provider_write_access(request, configured)
    try:
        model_manager.move_provider_to_front(provider_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"success": True, "message": f"供应商 {provider_id} 已移到首位"}


@router.get("/models/all")
async def get_all_models(request: Request):
    """获取模型标识和运行时可用性（供 Agent 定义下拉选择）"""
    from src.core.model_manager import get_model_manager
    from src.session_runtime.availability import list_runtime_models

    model_manager = get_model_manager()
    model_list = list_runtime_models(
        model_manager=model_manager,
        registry=_get_runtime_registry(request),
    )
    return {"models": model_list, "default": model_manager.get_default_model()}


@router.get("/model-params/defaults")
async def get_default_model_params():
    """获取全局默认模型参数（thinking_enabled / reasoning_effort / temperature / top_p）
    
    供前端在 agent 定义中未配置 model_params 时作为兜底值展示。
    """
    from src.core.model_manager import get_model_manager
    model_manager = get_model_manager()
    return {"default_params": model_manager.get_default_params()}


@router.put("/model-providers/default")
async def set_default_model(body: dict[str, str]):
    """设置默认模型（已废弃：模型选择由 agents_config.json 的 agent 定义控制）"""
    from src.core.model_manager import get_model_manager

    # 保留空操作向后兼容，实际不再存储全局默认模型
    return {
        "success": True,
        "message": "模型选择已改为由 agents_config.json 的 agent 定义控制，不再支持设置全局默认模型",
    }

# ============ 压缩配置 API ============

@router.get("/compression/config")
async def get_compression_config():
    """获取压缩配置"""
    from src.compression.config import get_compression_config_manager
    
    config_manager = get_compression_config_manager()
    return config_manager.get_all_config()


@router.put("/compression/config")
async def update_compression_config(body: dict[str, Any]):
    """更新压缩配置"""
    from src.compression.config import get_compression_config_manager
    
    config_manager = get_compression_config_manager()
    
    try:
        # 更新各个配置部分
        _SECTIONS = ("general", "micro_compact", "full_compact",
                     "reactive_compact", "post_compact", "transcript")
        for section in _SECTIONS:
            if section in body:
                config_manager.update_section(section, body[section])
        
        return {"success": True, "message": "压缩配置已更新"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/compression/stats")
async def get_compression_stats(request: Request, session_id: str | None = None):
    """获取指定会话的压缩统计信息。"""
    if not session_id:
        return None
    session = access_session(_get_session_manager(request), session_id, principal=web_principal(request), check_entry=False)
    if session is None:
        raise HTTPException(status_code=404, detail=f"未找到会话 {session_id}")

    from src.compression.checker import get_compression_checker

    return get_compression_checker().get_context_stats(
        messages=session.lc_messages, model_override=session.model_id,
    )


@router.get("/compression/logs")
async def get_compression_logs():
    """获取压缩日志"""
    from src.compression.transcript import get_transcript_saver
    
    saver = get_transcript_saver()
    return {
        "logs": saver.get_all_logs(),
        "summary": saver.get_log_summary()
    }

