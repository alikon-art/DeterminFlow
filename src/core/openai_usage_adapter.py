"""把 JSON/beta 流中 type=chunk 的有效 chunk.usage 交给现有转换。

langchain-openai 1.3.3 在 beta 流里只读事件顶层 usage。合法用量实际在
chunk.usage。这里复制一份再调用父类，原事件保持不变。普通非 beta 事件
原样委托。缺字段、空对象和非法数值不提升，避免父类把缺失计数补成 0。
完整响应保留供应商的 reasoning_content，用于同轮工具续答。
"""

from typing import Any

import openai
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI


def _legal_token_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _promotable_nested_usage(event: dict) -> dict[str, Any] | None:
    if event.get("type") != "chunk" or event.get("usage") is not None:
        return None
    nested = event.get("chunk")
    usage = nested.get("usage") if isinstance(nested, dict) else None
    if not isinstance(usage, dict):
        return None
    if "prompt_tokens" not in usage or "completion_tokens" not in usage:
        return None
    if not _legal_token_count(usage.get("prompt_tokens")):
        return None
    if not _legal_token_count(usage.get("completion_tokens")):
        return None
    total = usage.get("total_tokens")
    if "total_tokens" in usage and total is not None and not _legal_token_count(total):
        return None
    return usage


class UsageSafeChatOpenAI(ChatOpenAI):
    """在 ChatOpenAI 的转换上补齐用量与思考元数据。"""

    def _create_chat_result(
        self,
        response: dict | openai.BaseModel,
        generation_info: dict | None = None,
    ) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        choices = response["choices"] if isinstance(response, dict) else response.choices
        for choice, generation in zip(choices, result.generations, strict=True):
            if not isinstance(generation.message, AIMessage):
                continue
            if isinstance(choice, dict):
                reasoning = choice["message"].get("reasoning_content")
            else:
                reasoning = getattr(choice.message, "reasoning_content", None)
            if isinstance(reasoning, str) and reasoning:
                generation.message.additional_kwargs["reasoning_content"] = reasoning
        return result

    def _get_generation_chunk_from_completion(
        self, completion: openai.BaseModel,
    ) -> ChatGenerationChunk:
        chunk = super()._get_generation_chunk_from_completion(completion)
        # The structured stream already emitted this reasoning as deltas.
        chunk.message.additional_kwargs.pop("reasoning_content", None)
        return chunk

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ):
        usage = _promotable_nested_usage(chunk) if isinstance(chunk, dict) else None
        if usage is not None:
            chunk = {**chunk, "usage": dict(usage)}
        return super()._convert_chunk_to_generation_chunk(
            chunk,
            default_chunk_class,
            base_generation_info,
        )
