from __future__ import annotations

import pytest

from openai import AuthenticationError, NotFoundError, PermissionDeniedError, RateLimitError
from httpx import Request, Response

from src.agent.invocation_events import public_stream_error
from src.core.provider_errors import (
    classify_provider_error,
    classify_provider_error_code,
    is_permanent_provider_error,
    normalize_provider_error_messages,
    normalize_upstream_error_messages,
    present_session_error,
)
from src.core.llm_client import ModelCredentialNotConfiguredError
from src.extension_api import CliProviderError


class _ProviderFailure(Exception):
    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.body = {"error": {"code": code}} if code else {}
        self.status_code = status_code
        self.llm_provider_usage_status = "unavailable_on_failed_attempt"


def sdk_error(cls, status_code: int, message: str, *, code: str | None = None):
    """Build an SDK status error the way the OpenAI client does for a relay reply."""
    body = {"error": {"message": message, "type": "new_api_error", "param": "", "code": code}}
    response = Response(
        status_code,
        request=Request("POST", "https://example.com/v1/chat/completions"),
        json=body,
    )
    return cls(f"Error code: {status_code} - {body}", response=response, body=body["error"])


# Legacy and current quota codes, provider permission, bad request, rate
# limit, authentication, transient upstream failure and unknown errors are
# independently classified.
@pytest.mark.parametrize(
    ("error", "expected_code", "expected_provider_code", "permanent"),
    [
        (
            _ProviderFailure(
                "relay rejected secret-key-123",
                code="insufficient_user_quota",
                status_code=403,
            ),
            "quota_exhausted",
            "provider_quota_exhausted",
            True,
        ),
        (
            _ProviderFailure(
                "public credential quota exceeded",
                code="pre_consume_token_quota_failed",
                status_code=403,
            ),
            "quota_exhausted",
            "provider_quota_exhausted",
            True,
        ),
        (
            _ProviderFailure("forbidden", status_code=403),
            "authentication_failed",
            "provider_permission_denied",
            True,
        ),
        (
            _ProviderFailure("bad request", status_code=400),
            "bad_request",
            "provider_bad_request",
            True,
        ),
        (_ProviderFailure("limited", status_code=429), "rate_limited", None, False),
        (
            _ProviderFailure("unauthorized", status_code=401),
            "authentication_failed",
            "provider_auth_failed",
            True,
        ),
        (
            _ProviderFailure("upstream failed", status_code=503),
            "service_unavailable",
            None,
            False,
        ),
        (
            _ProviderFailure("unrecognized provider failure"),
            "unknown",
            None,
            False,
        ),
    ],
)
def test_provider_failures_are_classified_without_exposing_raw_messages(
    error: Exception,
    expected_code: str,
    expected_provider_code: str | None,
    permanent: bool,
) -> None:
    provider = {
        "error_messages": {
            expected_code: f"display:{expected_code}",
        }
    }

    presented = present_session_error(error, provider)

    assert presented.code == expected_code
    assert presented.message == f"display:{expected_code}"
    assert presented.provider_error_code == expected_provider_code
    assert classify_provider_error_code(error) == expected_provider_code
    assert is_permanent_provider_error(error) is permanent
    assert "secret-key-123" not in presented.message
    assert "insufficient_user_quota" not in presented.message


def test_non_provider_failure_uses_generic_session_message() -> None:
    presented = present_session_error(RuntimeError("private runtime detail"))

    assert presented.code == "session_failed"
    assert presented.message == "会话运行失败，请稍后再试"
    assert presented.provider_error_code is None
    assert is_permanent_provider_error(RuntimeError("private runtime detail")) is False


def test_missing_provider_credential_uses_authentication_copy() -> None:
    presented = present_session_error(
        ModelCredentialNotConfiguredError("private provider id"),
        {"error_messages": {"authentication_failed": "公益模型授权已失效"}},
    )

    assert presented.code == "authentication_failed"
    assert presented.message == "公益模型授权已失效"


def test_invalid_provider_mapping_falls_back_to_generic_provider_copy() -> None:
    error = _ProviderFailure("limited", status_code=429)

    presented = present_session_error(
        error,
        {"error_messages": {"unexpected": "should not render"}},
    )

    assert presented.code == "rate_limited"
    assert presented.message == "模型请求过于频繁，请稍后再试"


def test_provider_error_message_mapping_is_trimmed_and_validated() -> None:
    assert normalize_provider_error_messages(
        {"quota_exhausted": "  公益模型额度已用完  "}
    ) == {"quota_exhausted": "公益模型额度已用完"}

    with pytest.raises(ValueError, match="Unsupported provider error message code"):
        normalize_provider_error_messages({"unsupported": "message"})
    with pytest.raises(ValueError, match="1-200 characters"):
        normalize_provider_error_messages({"unknown": " "})
    with pytest.raises(ValueError, match="1-200 characters"):
        normalize_provider_error_messages({"unknown": "x" * 201})


@pytest.mark.parametrize(
    "raw_code",
    [
        "model_not_found",
        "modelNotFound",
        "model_not_supported",
        "unsupported_model",
        "model_not_available",
    ],
)
def test_model_unavailable_404_and_raw_codes_are_classified_as_permanent(raw_code: str) -> None:
    error = _ProviderFailure("upstream model missing", code=raw_code, status_code=404)

    assert classify_provider_error_code(error) == "provider_model_unavailable"
    assert classify_provider_error(error) == "model_unavailable"
    assert is_permanent_provider_error(error) is True
    presented = present_session_error(error)
    assert presented.code == "model_unavailable"
    assert presented.provider_error_code == "provider_model_unavailable"
    assert presented.message == "当前账号不能使用该模型，换一个模型后再发送"
    assert "稍后再试" not in presented.message


def test_openai_not_found_error_for_model_is_permanent_but_plain_404_is_not() -> None:
    request = Request("POST", "https://example.com/v1/chat/completions")
    model_404 = NotFoundError(
        "The model `gpt-99` does not exist or you do not have access to it.",
        response=Response(404, request=request),
        body={"error": {"message": "The model `gpt-99` does not exist."}},
    )
    plain_404 = _ProviderFailure("route /v1/unknown not found", status_code=404)

    assert classify_provider_error_code(model_404) == "provider_model_unavailable"
    assert classify_provider_error(model_404) == "model_unavailable"
    assert is_permanent_provider_error(model_404) is True

    assert classify_provider_error_code(plain_404) is None
    assert classify_provider_error(plain_404) == "unknown"
    assert is_permanent_provider_error(plain_404) is False


def test_bad_request_400_presents_bad_request_without_retry_hint() -> None:
    error = _ProviderFailure("invalid payload", status_code=400)

    presented = present_session_error(error)
    assert presented.code == "bad_request"
    assert presented.provider_error_code == "provider_bad_request"
    assert presented.message == "模型请求被拒绝"
    assert "稍后再试" not in presented.message
    assert is_permanent_provider_error(error) is True


def test_classification_precedence_quota_before_model_unavailable_before_400() -> None:
    quota_on_404 = _ProviderFailure(
        "insufficient quota for model", code="insufficient_quota", status_code=404
    )
    model_on_400 = _ProviderFailure(
        "The 'gpt-6.2-sol' model is not supported when using Codex with a ChatGPT account.",
        status_code=400,
    )

    assert classify_provider_error_code(quota_on_404) == "provider_quota_exhausted"
    assert classify_provider_error(quota_on_404) == "quota_exhausted"
    assert classify_provider_error_code(model_on_400) == "provider_model_unavailable"
    assert classify_provider_error(model_on_400) == "model_unavailable"


def test_cli_provider_error_model_unavailable_is_presented_and_permanent() -> None:
    error = CliProviderError(
        "The 'gpt-6.2-sol' model is not supported",
        code="model_unavailable",
        status_code=404,
    )

    presented = present_session_error(error)
    assert presented.code == "model_unavailable"
    assert presented.provider_error_code == "provider_model_unavailable"
    assert presented.message == "当前账号不能使用该模型，换一个模型后再发送"
    assert is_permanent_provider_error(error) is True


def test_provider_error_message_allowlist_and_public_stream_error_accept_new_codes() -> None:
    normalized = normalize_provider_error_messages(
        {
            "model_unavailable": "自定义模型不可用文案",
            "bad_request": "自定义请求被拒文案",
        }
    )
    assert normalized == {
        "model_unavailable": "自定义模型不可用文案",
        "bad_request": "自定义请求被拒文案",
    }

    assert public_stream_error("model_unavailable") == {
        "code": "model_unavailable",
        "message": "当前账号不能使用该模型，换一个模型后再发送",
    }
    assert public_stream_error("provider_model_unavailable") == {
        "code": "provider_model_unavailable",
        "message": "当前账号不能使用该模型，换一个模型后再发送",
    }
    assert public_stream_error("bad_request") == {
        "code": "bad_request",
        "message": "模型请求被拒绝",
    }


def test_transient_5xx_and_429_with_model_text_are_not_misclassified_as_model_unavailable() -> None:
    unavailable_503 = _ProviderFailure(
        "The model is currently unavailable",
        status_code=503,
    )
    overloaded_529 = _ProviderFailure(
        "The model is currently unavailable or overloaded",
        status_code=529,
    )
    rate_limited_429 = _ProviderFailure(
        "model is overloaded",
        status_code=429,
    )
    unsupported_400 = _ProviderFailure(
        "model is not supported",
        status_code=400,
    )

    assert is_permanent_provider_error(unavailable_503) is False
    assert classify_provider_error_code(unavailable_503) is None
    assert classify_provider_error(unavailable_503) == "service_unavailable"
    assert present_session_error(unavailable_503).code == "service_unavailable"

    assert is_permanent_provider_error(overloaded_529) is False
    assert classify_provider_error_code(overloaded_529) is None
    assert classify_provider_error(overloaded_529) == "service_unavailable"

    assert is_permanent_provider_error(rate_limited_429) is False
    assert classify_provider_error_code(rate_limited_429) is None
    assert classify_provider_error(rate_limited_429) == "rate_limited"

    assert is_permanent_provider_error(unsupported_400) is True
    assert classify_provider_error_code(unsupported_400) == "provider_model_unavailable"
    assert classify_provider_error(unsupported_400) == "model_unavailable"


def test_permission_denied_default_copy_differs_from_invalid_credentials() -> None:
    forbidden = sdk_error(PermissionDeniedError, 403, "forbidden")
    unauthorized = sdk_error(AuthenticationError, 401, "invalid token")

    presented = present_session_error(forbidden)
    assert presented.code == "authentication_failed"
    assert presented.provider_error_code == "provider_permission_denied"
    assert presented.message == "模型服务拒绝访问"
    assert present_session_error(unauthorized).message == "模型服务凭据无效"

    registered = {"error_messages": {"authentication_failed": "公益模型凭据已失效"}}
    assert present_session_error(forbidden, registered).message == "公益模型凭据已失效"
    unrelated = {"error_messages": {"quota_exhausted": "公益模型额度已用完"}}
    assert present_session_error(forbidden, unrelated).message == "模型服务拒绝访问"


def test_upstream_error_messages_are_normalized() -> None:
    assert normalize_upstream_error_messages(None) == {}
    assert normalize_upstream_error_messages({}) == {}
    assert normalize_upstream_error_messages(
        {" Insufficient-User Quota ": "  公共额度用完了  ", "k" * 64: "字" * 200}
    ) == {"insufficient_user_quota": "公共额度用完了", "k" * 64: "字" * 200}
    assert len(normalize_upstream_error_messages({f"code_{i}": "提示" for i in range(32)})) == 32


@pytest.mark.parametrize(
    ("value", "match"),
    [
        (["insufficient_user_quota"], "must be an object"),
        ({"": "提示"}, "1-64 characters"),
        ({"  ": "提示"}, "1-64 characters"),
        ({7: "提示"}, "1-64 characters"),
        ({"k" * 65: "提示"}, "1-64 characters"),
        ({f"code_{i}": "提示" for i in range(33)}, "at most 32"),
        ({"code": 7}, "must be a string"),
        ({"code": " "}, "1-200 characters"),
        ({"code": "字" * 201}, "1-200 characters"),
    ],
)
def test_invalid_upstream_error_messages_are_rejected(value, match) -> None:
    with pytest.raises(ValueError, match=match):
        normalize_upstream_error_messages(value)


def test_upstream_copy_precedes_category_copy_and_core_default() -> None:
    error = sdk_error(PermissionDeniedError, 403, "denied", code="Insufficient-User-Quota")
    upstream = {"insufficient_user_quota": "公共额度用完了"}
    category = {"quota_exhausted": "公益模型额度已用完"}

    def message(failure, **config) -> str:
        return present_session_error(failure, config).message

    assert message(error, upstream_error_messages=upstream, error_messages=category) == "公共额度用完了"
    assert message(error, error_messages=category) == "公益模型额度已用完"
    assert message(error, upstream_error_messages={"other": "其他"}, error_messages=category) == "公益模型额度已用完"
    assert message(error) == "模型额度或余额不足"
    # 一张表写坏时，另一张仍然有效。
    assert message(error, upstream_error_messages={"": "坏"}, error_messages=category) == "公益模型额度已用完"
    assert message(error, upstream_error_messages=upstream, error_messages={"bad": "坏"}) == "公共额度用完了"

    without_code = sdk_error(PermissionDeniedError, 403, "denied", code="")
    assert message(without_code, upstream_error_messages=upstream) == "模型服务拒绝访问"

    not_provider = RuntimeError("private")
    not_provider.code = "insufficient_user_quota"
    presented = present_session_error(not_provider, {"upstream_error_messages": upstream})
    assert (presented.code, presented.message) == ("session_failed", "会话运行失败，请稍后再试")


def test_upstream_copy_keeps_the_retry_suffix() -> None:
    error = sdk_error(RateLimitError, 429, "limited", code="rate_limit_exceeded")
    error.retry_after = 90
    presented = present_session_error(
        error, {"upstream_error_messages": {"rate_limit_exceeded": "请求太多，请稍后再试"}}
    )
    assert presented.message == "请求太多，约 2 分钟后可再试"


@pytest.mark.parametrize(
    ("raw_code", "raw_message", "expected"),
    [
        (
            "insufficient_user_quota",
            "用户额度不足, 剩余额度: ＄-0.004290 (request id: 20261223000000)",
            "公共额度暂时用完了",
        ),
        ("pre_consume_token_quota_failed", "public credential quota exceeded", "今日额度已用完"),
    ],
)
def test_relay_quota_codes_each_use_their_own_copy(raw_code, raw_message, expected) -> None:
    presented = present_session_error(
        sdk_error(PermissionDeniedError, 403, raw_message, code=raw_code),
        {"upstream_error_messages": {
            "insufficient_user_quota": "公共额度暂时用完了",
            "pre_consume_token_quota_failed": "今日额度已用完",
        }},
    )
    assert presented.code == "quota_exhausted"
    assert presented.provider_error_code == "provider_quota_exhausted"
    assert presented.message == expected


@pytest.mark.parametrize(
    "message",
    [
        "该令牌无权访问模型 minimax-m2.7 (request id: 20261223000000)",
        "This token has no access to model minimax-m2.7 (request id: 20261223000000)",
        "該令牌無權存取模型 minimax-m2.7 (request id: 20261223000000)",
    ],
    ids=["zh-hans", "en", "zh-hant"],
)
def test_token_without_model_access_is_presented_as_model_unavailable(message: str) -> None:
    error = sdk_error(PermissionDeniedError, 403, message, code="")

    presented = present_session_error(error)
    assert classify_provider_error(error) == presented.code == "model_unavailable"
    assert presented.message == "当前账号不能使用该模型，换一个模型后再发送"
    assert classify_provider_error_code(error) == "provider_permission_denied"
    assert presented.provider_error_code == "provider_permission_denied"
    assert is_permanent_provider_error(error) is True


@pytest.mark.parametrize(
    "message",
    [
        "该令牌无权访问任何模型",
        "This token has no access to any models",
        "該令牌無權存取任何模型",
        "您的 IP 不在令牌允许访问的列表中",
        "无权访问 vip 分组",
    ],
)
def test_other_permission_denials_stay_authentication_failures(message: str) -> None:
    error = sdk_error(PermissionDeniedError, 403, f"{message} (request id: 20261223000000)", code="")

    assert classify_provider_error(error) == "authentication_failed"
    assert classify_provider_error_code(error) == "provider_permission_denied"


def test_model_access_wording_only_applies_to_permission_denied() -> None:
    error = sdk_error(AuthenticationError, 401, "该令牌无权访问模型 minimax-m2.7", code="")

    assert classify_provider_error(error) == "authentication_failed"
