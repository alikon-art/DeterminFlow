"""LLM 配置工厂 - 根据 Provider Adapter 创建对应的聊天模型客户端。"""
import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import re
from typing import Any, Literal

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables.config import ensure_config, merge_configs
from langchain_openai.chat_models import base as openai_base

from src.core.openai_usage_adapter import UsageSafeChatOpenAI

import os
import warnings

from src.core.moderation_recovery import (
    apply_submitted_recovery_headers,
    is_moderation_transport_error,
)
from src.core.provider_errors import (
    classify_provider_error_code,
    is_permanent_provider_error,
)
from src.core.model_call_metering import (
    attach_resolved_model_id,
    wrap_llm_with_model_call_metering,
)
from src.core.model_timeout import (
    MODEL_TIMEOUT_ATTR,
    DeadlineClock,
    ModelInvocationTimeout,
    activate_clock,
    assign_request_timeouts,
    chunk_has_model_output,
    deactivate_clock,
    install_anthropic_transport_timeout,
    invocation_limit_seconds,
    resolve_model_timeout_bounds,
    wrap_llm_with_invocation_deadline,
)
from src.core.task_execution_budget import wrap_llm_with_execution_budget

logger = logging.getLogger(__name__)
REQUEST_FINGERPRINT_HEADER = "X-DeterminFlow-Request-Fingerprint"
_RECOVERY_SUBMISSION_FLAG = "_determinflow_recovery_submission"
_REQUEST_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")
_SUPPRESS_WRAPPER_RETRY: ContextVar[bool] = ContextVar(
    "determinflow_suppress_llm_wrapper_retry",
    default=False,
)


@contextmanager
def suppress_llm_wrapper_retry(enabled: bool = True) -> Iterator[None]:
    """在作用域内将 _wrap_llm_with_retry 的有效重试次数置 0，保留流追踪与异常打标。"""
    token = _SUPPRESS_WRAPPER_RETRY.set(bool(enabled))
    try:
        yield
    finally:
        _SUPPRESS_WRAPPER_RETRY.reset(token)


def _apply_request_fingerprint_headers(
    kwargs: dict[str, Any],
    request_fingerprint: str | None,
) -> None:
    """Attach the opaque Workflow retry-routing header when a digest is present."""
    fingerprint = str(request_fingerprint or "").strip()
    if not fingerprint:
        return
    if _REQUEST_FINGERPRINT_RE.fullmatch(fingerprint) is None:
        raise ValueError(
            "request_fingerprint must be a 64-character SHA-256 hex digest"
        )
    headers = dict(kwargs.get("default_headers") or {})
    headers[REQUEST_FINGERPRINT_HEADER] = fingerprint
    kwargs["default_headers"] = headers


class ModelCredentialNotConfiguredError(ValueError):
    """The selected model provider has no usable API credential."""


class ModelConfigurationNotAvailableError(ValueError):
    """No configured provider/model is available for an actual LLM call."""


# ============================================================
# Monkey Patch 版本兼容性检查
# ============================================================

_EXPECTED_LANGCHAIN_OPENAI_VERSIONS = {"1.3"}  # 与 requirements.txt 锁定版本一致
try:
    import langchain_openai as _lc_openai_pkg
    _lc_version = getattr(_lc_openai_pkg, "__version__", "unknown")
    _lc_major_minor = ".".join(_lc_version.split(".")[:2]) if _lc_version != "unknown" else "unknown"
    if _lc_major_minor not in _EXPECTED_LANGCHAIN_OPENAI_VERSIONS:
        logger.warning(
            f"langchain_openai {_lc_version} 未在已验证版本 {_EXPECTED_LANGCHAIN_OPENAI_VERSIONS} 中，"
            f"Monkey Patch 可能不兼容。若出现 AttributeError 或行为异常，请降级 langchain-openai。"
        )
    else:
        logger.debug(f"langchain_openai {_lc_version} 版本检查通过")
except ImportError:
    logger.warning("langchain_openai 未安装，Monkey Patch 跳过")


# ============================================================
# Monkey Patch 1: 消息转换 - 将 reasoning_content 传回 API
# ============================================================

_original_convert_message_to_dict = openai_base._convert_message_to_dict


def _patched_convert_message_to_dict(
    message: BaseMessage,
    api: Literal["chat/completions", "responses"] = "chat/completions",
) -> dict:
    """
    修补版本的消息转换函数，支持 DeepSeek V4 的 reasoning_content

    DeepSeek V4 思考模式要求：
    - 在多轮对话中，必须将之前的 reasoning_content 传回 API
    - reasoning_content 应该在 AIMessage 的 additional_kwargs 中
    """
    message_dict = _original_convert_message_to_dict(message, api)

    # 如果是 AIMessage 且包含 reasoning_content，添加到消息字典中
    if isinstance(message, AIMessage) and hasattr(message, "additional_kwargs"):
        reasoning_content = message.additional_kwargs.get("reasoning_content")
        if reasoning_content:
            message_dict["reasoning_content"] = reasoning_content
            logger.debug(f"[PATCH 1] 添加 reasoning_content 到消息字典 (长度: {len(reasoning_content)})")

    if api == "responses":
        content = message_dict.get("content")
        if isinstance(content, list):
            message_dict["content"] = [
                _responses_image_block(block) for block in content
            ]

    return message_dict


def _responses_image_block(block: Any) -> Any:
    """Keep data-URI image_url blocks valid for the Responses API."""
    if not isinstance(block, dict) or block.get("type") != "image_url":
        return block
    image = block.get("image_url")
    url = image.get("url") if isinstance(image, dict) else None
    if not isinstance(url, str) or not url.startswith("data:image/"):
        return block
    converted = {"type": "input_image", "image_url": url}
    if isinstance(image, dict) and image.get("detail"):
        converted["detail"] = image["detail"]
    return converted


openai_base._convert_message_to_dict = _patched_convert_message_to_dict


# ============================================================
# Monkey Patch 2: 响应解析 - 从 API 响应提取 reasoning_content
# ============================================================

_original_convert_delta_to_message_chunk = openai_base._convert_delta_to_message_chunk


def _patched_convert_delta_to_message_chunk(
    _dict: Any,
    default_class: Any,
) -> Any:
    """
    修补版本的 delta 转换函数，支持提取 reasoning_content

    DeepSeek V4 在流式响应中会返回 reasoning_content 字段，
    需要：
    1. 将其作为 chunk 的直接属性（用于流式显示）
    2. 将其添加到 additional_kwargs（用于多轮对话传回）
    """
    chunk = _original_convert_delta_to_message_chunk(_dict, default_class)

    # 如果响应中包含 reasoning_content，进行双重处理
    if "reasoning_content" in _dict:
        reasoning_content = _dict.get("reasoning_content")
        if reasoning_content:
            # 1. 作为 chunk 的直接属性（用于 session.py 中的流式提取）
            # 使用 setattr 防止 frozen/cached_property 对象抛出 AttributeError
            try:
                setattr(chunk, "reasoning_content", reasoning_content)
            except AttributeError:
                pass  # 某些 frozen/cached_property 对象无法设置额外属性

            # 2. 添加到 additional_kwargs（用于多轮对话时传回 API）
            if hasattr(chunk, "additional_kwargs"):
                chunk.additional_kwargs["reasoning_content"] = reasoning_content

    return chunk


openai_base._convert_delta_to_message_chunk = _patched_convert_delta_to_message_chunk


# ============================================================
# 应用补丁完成
# ============================================================

logger.info("已应用 DeepSeek V4 reasoning_content 支持补丁")


def _reject_cli_agent_model(resolved: str, model_manager: Any) -> None:
    """cli_agent Provider 给出的是运行时工厂，不能构造原生聊天客户端。"""
    provider_id, model_name = resolved.split(":", 1)
    if model_manager.get_provider(provider_id) is None:
        return
    try:
        api_format = model_manager.get_provider_api_format(provider_id, model_name)
    except ValueError:
        return
    if api_format == "cli_agent":
        raise ModelConfigurationNotAvailableError(
            f"模型 {resolved} 属于 CLI 委托运行时，不能作为原生模型客户端使用"
        )


def _resolve_provider_config(
    model_override: str,
    model_manager: Any,
) -> tuple[str, str, str, str, dict]:
    """解析 provider_id:model_name 格式，返回 (provider_id, model_name, api_key, base_url, provider_config)。

    Raises:
        ValueError: provider 不存在或格式不正确
    """
    provider_id, model_name = model_override.split(":", 1)
    provider_config = model_manager.get_provider(provider_id)
    if not provider_config:
        raise ModelConfigurationNotAvailableError(
            f"供应商 {provider_id} 不存在；请在设置页选择可用模型"
        )
    if model_name not in provider_config.get("models", []):
        raise ModelConfigurationNotAvailableError(
            f"模型 {model_override} 未配置；请在设置页选择可用模型"
        )
    api_key = provider_config.get("api_key", "")
    if not api_key:
        raise ModelCredentialNotConfiguredError(
            f"Provider {provider_id} 的 api_key 未配置；"
            "请在模型设置页面填写，或在 models_config.json 中引用环境变量"
        )
    return provider_id, model_name, api_key, provider_config["base_url"], provider_config


def _merge_params(
    model_manager: Any,
    provider_id: str,
    model_name: str,
    provider_config: dict,
    model_params: dict | None,
    kwargs: dict,
) -> dict:
    """合并模型参数和 provider 超参数到 kwargs（原地修改）。

    合并优先级: agent model_params > defaults；provider hyperparams 作为 fallback。

    具体字段选择、校验和 API 参数映射由 Provider Adapter 完成。
    """
    # 合并模型参数：agent model_params > defaults
    defaults = model_manager.get_default_params()
    merged_params = dict(defaults)
    if model_params:
        merged_params.update(
            {
                key: value
                for key, value in model_params.items()
                if value is not None or key in {"response_format", "thinking_budget"}
            }
        )
        if (
            model_params.get("reasoning_effort") is not None
            and "thinking_budget" not in model_params
            and model_manager.get_model_provider_type(provider_id, model_name) == "qwen"
        ):
            # A selected effort overrides an inherited Qwen budget. Explicit
            # legacy budget configurations still take the budget path.
            merged_params["thinking_budget"] = None

    request = model_manager.build_provider_request(
        provider_id, merged_params, provider_config, model_name=model_name
    )
    for name, value in request.get("client_kwargs", {}).items():
        kwargs.setdefault(name, value)
    if request.get("extra_body"):
        kwargs.setdefault("extra_body", {}).update(request["extra_body"])
    if request.get("model_kwargs"):
        kwargs.setdefault("model_kwargs", {}).update(request["model_kwargs"])
    return merged_params


def _resolve_model_override(model_override: str | None, model_manager) -> str:
    """
    将 model_override 解析为标准 "provider_id:model_name" 格式。

    支持三种输入：
    1. 新格式 "provider_id:model_name" → 直接返回
    2. 纯模型名 → 在所有 provider 的 models 列表中查找匹配，返回 "pid:model_name"
    3. None → 使用默认模型

    Returns:
        "provider_id:model_name" 格式的字符串

    Raises:
        ValueError: 无法解析时抛出
    """
    # 新格式：直接返回
    if model_override and ":" in model_override:
        return model_override

    # 旧格式：纯模型名，按名称查找供应商
    if model_override:
        for pid, pconfig in model_manager.get_all_providers().items():
            if model_override in pconfig.get("models", []):
                return f"{pid}:{model_override}"

    # 使用默认模型（从 agents_config.json main agent 读取）
    default_model = model_manager.get_default_model()
    if default_model and ":" in default_model:
        return default_model

    raise ModelConfigurationNotAvailableError(
        "尚未配置可用模型；请先在设置页添加供应商和模型"
    )


def _wrap_llm_with_retry(llm: BaseChatModel, retry_config: dict) -> BaseChatModel:
    """
    为 ChatOpenAI 实例的 ainvoke 和 astream 方法注入自动重试机制。

    当 LLM 调用失败（限流、5xx、网络不可达等瞬时错误），自动按配置的重试次数
    和间隔时间重试；额度、鉴权、权限和非法请求属于永久性错误，立即抛出。
    一旦已经向调用方输出部分流，不再原地重试。最后一次失败抛出原始异常。

    Args:
        llm: ChatOpenAI 实例
        retry_config: {"max_retries": 3, "delays": [5, 15, 30]}

    Returns:
        包装后的 ChatOpenAI 实例（就地修改）
    """
    max_retries = max(0, int(retry_config.get("max_retries", 3)))
    delays = retry_config.get("delays", [5, 15, 30])

    # 确保 delays 长度足够（不足时用最后一个值填充）
    delays = list(delays)
    while len(delays) < max_retries:
        delays.append(delays[-1] if delays else 30)

    # ---- 包装 ainvoke ----
    original_ainvoke = llm.ainvoke

    class _StreamingCallbackTracker(BaseCallbackHandler):
        """Observe chunks emitted by ``ainvoke`` through LangChain callbacks."""

        def __init__(self):
            self.chunk_count = 0

        def on_llm_new_token(self, token, **kwargs):
            if token or chunk_has_model_output(kwargs.get("chunk")):
                self.chunk_count += 1

    def _tracked_ainvoke_arguments(args, kwargs, tracker):
        tracked_args = list(args)
        tracked_kwargs = dict(kwargs)
        tracker_config = {"callbacks": [tracker]}
        if tracked_args:
            tracked_args[0] = merge_configs(
                ensure_config(tracked_args[0]),
                tracker_config,
            )
        else:
            tracked_kwargs["config"] = merge_configs(
                ensure_config(tracked_kwargs.get("config")),
                tracker_config,
            )
        return tuple(tracked_args), tracked_kwargs

    def _mark_failed_provider_usage(error, *, partial_stream_emitted):
        # Failed provider calls frequently have no final usage payload. Keep
        # this explicit on the propagated error in addition to the audit log.
        provider_error_code = classify_provider_error_code(error)
        recovery_submission = bool(getattr(llm, _RECOVERY_SUBMISSION_FLAG, False))
        for attribute, value in (
            ("llm_partial_stream_emitted", partial_stream_emitted),
            ("llm_provider_usage_status", "unavailable_on_failed_attempt"),
            ("llm_recovery_submission", recovery_submission),
            (
                "llm_retry_suppressed",
                partial_stream_emitted
                or recovery_submission
                or is_moderation_transport_error(error),
            ),
            ("provider_error_code", provider_error_code),
        ):
            if value is None and attribute == "provider_error_code":
                continue
            try:
                setattr(error, attribute, value)
            except (AttributeError, TypeError):
                pass

    def _should_retry_provider_error(
        error,
        *,
        kind: str,
        attempt: int,
        effective_max_retries: int,
        partial_stream_emitted: bool,
        extra: str = "",
    ) -> bool:
        if partial_stream_emitted:
            logger.error(
                f"LLM {kind} 在输出开始后中断；拒绝原地重试以避免拼接重复响应 "
                f"(retry_suppressed=partial_stream, "
                f"provider_usage_status=unavailable_on_failed_attempt"
                f"{extra}, error={type(error).__name__})"
            )
            return False
        if isinstance(error, ModelInvocationTimeout):
            logger.error(
                f"LLM {kind} 已达到整段调用时限，停止重试 "
                f"(retry_suppressed=overall_timeout, "
                f"limit_seconds={error.limit_seconds:.3f}, "
                f"error={type(error).__name__})"
            )
            try:
                setattr(error, "llm_retry_suppressed", True)
            except (AttributeError, TypeError):
                pass
            return False
        provider_error_code = classify_provider_error_code(error)
        if getattr(llm, _RECOVERY_SUBMISSION_FLAG, False):
            logger.error(
                f"LLM {kind} 是内容审查恢复请求，禁止传输层重试 "
                f"(retry_suppressed=moderation_recovery_submission, "
                f"error={type(error).__name__})"
            )
            return False
        if is_moderation_transport_error(error):
            logger.error(
                f"LLM {kind} 收到结构化内容审查结果，禁止传输层重试 "
                f"(retry_suppressed=upstream_moderation, "
                f"error={type(error).__name__})"
            )
            return False
        if is_permanent_provider_error(error):
            logger.error(
                f"LLM {kind} 永久性供应商错误，不重试 "
                f"(provider_error_code={provider_error_code}, "
                f"error={type(error).__name__})"
            )
            return False
        if attempt < effective_max_retries:
            delay = delays[attempt]
            logger.warning(
                f"LLM {kind} 失败，将重试 "
                f"(attempt {attempt + 1}/{effective_max_retries}, "
                f"delay={delay}s, error={type(error).__name__})"
                "; provider_usage_status=unavailable_on_failed_attempt"
            )
            return True
        if effective_max_retries > 0:
            logger.error(
                f"LLM {kind} 失败，已耗尽所有重试 "
                f"(max_retries={effective_max_retries}, error={type(error).__name__})"
                "; provider_usage_status=unavailable_on_failed_attempt"
            )
        return False

    async def _backoff(clock: DeadlineClock, delay: float) -> None:
        # The sleep coroutine is created here so tests can patch this module's
        # asyncio.sleep. The deadline bounds only this wait, not later cleanup.
        await clock.bound(asyncio.sleep(delay))

    async def ainvoke_with_retry(input, *args, **kwargs):
        effective_max_retries = 0 if _SUPPRESS_WRAPPER_RETRY.get() else max_retries
        clock = DeadlineClock(invocation_limit_seconds(llm))
        last_error = None
        for attempt in range(effective_max_retries + 1):
            tracker = _StreamingCallbackTracker()
            tracked_args, tracked_kwargs = _tracked_ainvoke_arguments(
                args,
                kwargs,
                tracker,
            )
            token = activate_clock(clock)
            try:
                try:
                    return await original_ainvoke(
                        input,
                        *tracked_args,
                        **tracked_kwargs,
                    )
                except Exception as e:
                    last_error = e
                    partial_stream_emitted = tracker.chunk_count > 0
                    _mark_failed_provider_usage(
                        e,
                        partial_stream_emitted=partial_stream_emitted,
                    )
                    if not _should_retry_provider_error(
                        e,
                        kind="ainvoke",
                        attempt=attempt,
                        effective_max_retries=effective_max_retries,
                        partial_stream_emitted=partial_stream_emitted,
                        extra=f", chunks={tracker.chunk_count}",
                    ):
                        raise
            finally:
                deactivate_clock(token)
            await _backoff(clock, delays[attempt])
        raise last_error

    object.__setattr__(llm, 'ainvoke', ainvoke_with_retry)

    # ---- 包装 astream ----
    original_astream = llm.astream

    async def astream_with_retry(input, *args, **kwargs):
        effective_max_retries = 0 if _SUPPRESS_WRAPPER_RETRY.get() else max_retries
        clock = DeadlineClock(invocation_limit_seconds(llm))
        last_error = None
        stream_end = object()
        for attempt in range(effective_max_retries + 1):
            yielded_chunk = False
            stream = aiter(original_astream(input, *args, **kwargs))
            try:
                while True:
                    # Drop the clock context before yield so the caller's
                    # post-chunk work cannot see or extend this deadline.
                    token = activate_clock(clock)
                    try:
                        try:
                            chunk = await anext(stream)
                        except StopAsyncIteration:
                            chunk = stream_end
                    finally:
                        deactivate_clock(token)
                    if chunk is stream_end:
                        return
                    yielded_chunk = True
                    yield chunk
            except Exception as e:
                last_error = e
                _mark_failed_provider_usage(
                    e,
                    partial_stream_emitted=yielded_chunk,
                )
                # Once a chunk reached the consumer, restarting this request
                # would append a second response to the first partial one.
                # Let the enclosing Workflow attempt restart from a clean
                # output boundary instead.
                if not _should_retry_provider_error(
                    e,
                    kind="astream",
                    attempt=attempt,
                    effective_max_retries=effective_max_retries,
                    partial_stream_emitted=yielded_chunk,
                ):
                    raise
            finally:
                close = getattr(stream, "aclose", None)
                if close is not None:
                    await close()
            await _backoff(clock, delays[attempt])
        raise last_error

    object.__setattr__(llm, 'astream', astream_with_retry)

    logger.info(f"LLM 重试机制已注入: max_retries={max_retries}, delays={delays[:max_retries]}")
    return llm


class DeferredChatModel:
    """Delay model construction until a request needs the provider credential."""

    def __init__(
        self,
        factory_options: dict[str, Any],
        *,
        tools: list[Any] | None = None,
        bind_options: dict[str, Any] | None = None,
    ) -> None:
        self._factory_options = dict(factory_options)
        self._tools = list(tools) if tools is not None else None
        self._bind_options = dict(bind_options or {})
        self._delegate: Any = None

    def bind_tools(self, tools: list[Any], **kwargs) -> "DeferredChatModel":
        return DeferredChatModel(
            self._factory_options,
            tools=tools,
            bind_options=kwargs,
        )

    def _resolve(self) -> Any:
        if self._delegate is None:
            delegate = create_llm(**self._factory_options)
            if self._tools is not None:
                delegate = delegate.bind_tools(self._tools, **self._bind_options)
            self._delegate = delegate
        return self._delegate

    def invoke(self, *args, **kwargs):
        return self._resolve().invoke(*args, **kwargs)

    async def ainvoke(self, *args, **kwargs):
        return await self._resolve().ainvoke(*args, **kwargs)

    def stream(self, *args, **kwargs):
        yield from self._resolve().stream(*args, **kwargs)

    async def astream(self, *args, **kwargs):
        stream = aiter(self._resolve().astream(*args, **kwargs))
        try:
            async for chunk in stream:
                yield chunk
        finally:
            close = getattr(stream, "aclose", None)
            if close is not None:
                await close()


# Installed openai 2.44.0 AsyncResponses.create rejects these names, and
# LangChain 1.3.3 does not convert them. max_tokens, reasoning_effort,
# response_format, and verbosity stay because that version maps them.
_RESPONSES_UNSUPPORTED_PARAMETERS = (
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
)


def _omit_unsupported_responses_parameters(
    kwargs: dict[str, Any],
    *,
    model_id: str,
) -> None:
    """去掉 Responses 客户端上 SDK 会拒绝、且 Core 可能写入的字段。

    只处理构造参数、model_kwargs 和 extra_body 这三处入口。
    model_kwargs 和 extra_body 先浅拷贝，再从副本删除字段。
    调用方原来的嵌套字典保持不变，未知键也留在副本里。
    Chat Completions 不调用这个函数。警告只写参数名和模型标识。
    """
    _omit_named_responses_parameters(kwargs, model_id=model_id)
    for holder_name in ("model_kwargs", "extra_body"):
        holder = kwargs.get(holder_name)
        if isinstance(holder, dict):
            copied = dict(holder)
            _omit_named_responses_parameters(copied, model_id=model_id)
            kwargs[holder_name] = copied


def _omit_named_responses_parameters(
    mapping: dict[str, Any],
    *,
    model_id: str,
) -> None:
    for name in _RESPONSES_UNSUPPORTED_PARAMETERS:
        if name not in mapping:
            continue
        mapping.pop(name)
        logger.warning(
            "Responses API 忽略不支持的参数 %s，model=%s",
            name,
            model_id,
        )


def create_llm(
    model_override: str | None = None,
    model: str | None = None,
    streaming: bool = True,
    model_params: dict | None = None,
    provider_retries_enabled: bool = True,
    request_fingerprint: str | None = None,
    moderation_recovery: dict | None = None,
    **kwargs,
) -> BaseChatModel:
    """
    根据 Provider 声明创建 OpenAI-compatible 或 Anthropic 聊天模型实例。

    Args:
        model_override: 模型覆盖，格式 "provider_id:model_name"（新格式）或纯模型名（旧格式）
        model: 模型名称（旧格式，向后兼容）
        streaming: 是否支持流式输出，默认 True
        model_params: 模型参数字典，包含 thinking_enabled / reasoning_effort / temperature / top_p
                     未设置时从 models_config.json 的 default_params 继承
        provider_retries_enabled: 是否启用 SDK 与 Core Provider 传输重试；探针等一次性调用应关闭
        request_fingerprint: Workflow 节点 LLM 子会话的不透明 SHA-256 路由身份；
            未提供时不发送 X-DeterminFlow-Request-Fingerprint
        moderation_recovery: 上一次上游审查留下的最小恢复记录。仅在本次请求同时
            携带合法 workflow fingerprint 时，把来源 ID 和原因写入请求头。
        **kwargs: 传递给 Provider 客户端的额外参数

    Returns:
        配置好的聊天模型实例
    """
    from src.core.model_manager import get_model_manager

    model_manager = get_model_manager()

    # 第一阶段：解析为标准 "provider_id:model_name" 格式（无递归）
    resolved = _resolve_model_override(model_override, model_manager)
    _reject_cli_agent_model(resolved, model_manager)

    # 第二阶段：由 Provider Adapter 构造对应协议的客户端
    provider_id, model_name, api_key, base_url, provider_config = _resolve_provider_config(
        resolved, model_manager
    )
    try:
        api_format = model_manager.get_provider_api_format(provider_id, model_name)
        client_base_url = model_manager.get_provider_client_base_url(
            provider_id, base_url, model_name
        )
    except ValueError as exc:
        raise ModelConfigurationNotAvailableError(str(exc)) from exc
    merged_params = _merge_params(
        model_manager,
        provider_id,
        model_name,
        provider_config,
        model_params,
        kwargs,
    )
    # Core owns the 3-attempt schedule. The SDK retry count stays at zero so
    # those attempts are not multiplied. Explicit shorter caller timeouts were
    # already capped into these bounds and are not widened.
    timeout_bounds = resolve_model_timeout_bounds(kwargs)
    assign_request_timeouts(kwargs, timeout_bounds, api_format=api_format)
    _apply_request_fingerprint_headers(kwargs, request_fingerprint)
    recovery_submission = apply_submitted_recovery_headers(
        kwargs,
        moderation_recovery,
        fingerprint_present=bool(str(request_fingerprint or "").strip()),
    )

    logger.info(
        f"使用 ModelManager 配置: provider={provider_id}, model={model_name}, "
        f"thinking={merged_params.get('thinking_enabled')}, "
        f"temperature={merged_params.get('temperature')}"
    )

    # OpenAI-compatible 流式输出需显式请求 token usage。
    if streaming and api_format == "openai":
        model_kwargs = kwargs.get("model_kwargs", {})
        if "stream_options" not in model_kwargs:
            model_kwargs["stream_options"] = {"include_usage": True}
            kwargs["model_kwargs"] = model_kwargs

    if api_format == "anthropic":
        llm: BaseChatModel = ChatAnthropic(
            model=model_name,
            api_key=api_key,
            base_url=client_base_url,
            streaming=streaming,
            stream_usage=True,
            **kwargs,
        )
    else:
        if api_format == "openai_responses":
            kwargs["use_responses_api"] = True
            _omit_unsupported_responses_parameters(
                kwargs,
                model_id=f"{provider_id}:{model_name}",
            )
        llm = UsageSafeChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=client_base_url,
            streaming=streaming,
            **kwargs,
        )

    # 稳定身份只保留 provider_id:model_name，不把 api_key 或 base_url 附在实例上。
    attach_resolved_model_id(llm, resolved)
    if recovery_submission:
        object.__setattr__(llm, _RECOVERY_SUBMISSION_FLAG, True)
    object.__setattr__(llm, MODEL_TIMEOUT_ATTR, timeout_bounds)
    if api_format == "anthropic":
        install_anthropic_transport_timeout(llm, timeout_bounds)
    # The deadline sits inside metering. Its timer ends before metering's
    # finally reports usage, and it does not stay active across yield.
    wrap_llm_with_invocation_deadline(llm)
    wrap_llm_with_execution_budget(llm)
    # Metering sits inside transport retry and outside the token budget, so each
    # provider attempt is recorded once.
    wrap_llm_with_model_call_metering(llm)
    if provider_retries_enabled:
        retry_config = model_manager.get_retry_config()
        _wrap_llm_with_retry(llm, retry_config)

    logger.info(
        f"LLM 实例已创建: model={model_name}, temperature={kwargs.get('temperature', 'default')}, "
        f"streaming={streaming}"
    )
    return llm


def create_startup_llm(
    model_override: str | None = None,
    model: str | None = None,
    streaming: bool = True,
    model_params: dict | None = None,
    **kwargs,
) -> BaseChatModel | DeferredChatModel:
    """Create the startup model, deferring only missing-credential failures."""
    options = {
        "model_override": model_override,
        "model": model,
        "streaming": streaming,
        "model_params": model_params,
        **kwargs,
    }
    try:
        return create_llm(**options)
    except (ModelCredentialNotConfiguredError, ModelConfigurationNotAvailableError):
        logger.warning(
            "模型或凭据尚未配置，服务将继续启动；可在模型设置页面完成配置"
        )
        return DeferredChatModel(options)
