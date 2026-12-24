"""Review marketplace submissions through the local desktop API."""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import sys
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any, TextIO
from urllib.parse import urlparse
from uuid import UUID

DEFAULT_ENDPOINT = "http://127.0.0.1:8020"
_VERSION_ID_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_SLUG_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_TOKEN_KEY = re.compile(r"token", re.IGNORECASE)
_DISPLAY_FIELDS = (
    ("id", "版本 ID"),
    ("slug", "标识"),
    ("name", "名称"),
    ("summary", "摘要"),
    ("version", "版本"),
    ("status", "版本状态"),
    ("resource_status", "资源状态"),
    ("is_current", "当前版本"),
    ("sha256", "SHA-256"),
    ("size_bytes", "大小"),
    ("license", "许可"),
    ("review_reason", "原因"),
    ("suspension_reason", "下架原因"),
    ("submitted_at", "提交时间"),
    ("reviewed_at", "审核时间"),
)


class ReviewCliError(RuntimeError):
    def __init__(self, message: str, *, exit_code: int = 1):
        super().__init__(message)
        self.message = message
        self.exit_code = exit_code


def is_local_desktop_endpoint(value: str) -> bool:
    parsed = urlparse(value.strip())
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
        or not parsed.hostname
    ):
        return False
    host = parsed.hostname.lower()
    if host in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def sanitize_terminal(value: str) -> str:
    cleaned = _CONTROL_CHARS.sub("\ufffd", value.replace("\r", "\ufffd"))
    return "".join(
        "\ufffd" if unicodedata.category(char) == "Cf" else char for char in cleaned
    )


def format_submission(item: dict[str, Any], *, include_content: bool = False) -> str:
    lines: list[str] = []
    for key, label in _DISPLAY_FIELDS:
        if key not in item:
            continue
        rendered = _render_value(item.get(key))
        if rendered is None:
            continue
        if key in {"status", "resource_status"}:
            rendered = {
                "pending_review": "审核中",
                "published": "已发布",
                "rejected": "已拒绝",
                "suspended": "已下架",
            }.get(rendered, rendered)
        lines.append(f"{label}: {sanitize_terminal(rendered)}")
    if include_content and isinstance(item.get("content"), str):
        lines.append("正文:")
        lines.append(sanitize_terminal(item["content"]))
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="marketplace_review.py",
        description=(
            "通过本机桌面 API 审核资源广场投稿。"
            "请先在桌面客户端登录资源广场；本工具不接受令牌，也不连接远程官网。"
        ),
    )
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("DETERMINFLOW_REVIEW_ENDPOINT", DEFAULT_ENDPOINT),
        help="本机桌面 API 地址，默认 http://127.0.0.1:8020",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("queue", help="列出待审核投稿")

    show = subparsers.add_parser("show", help="显示投稿正文和审核字段")
    show.add_argument("version_id")

    approve = subparsers.add_parser("approve", help="通过待审核版本")
    approve.add_argument("version_id")
    approve.add_argument(
        "--sha256", required=True, help="期望的内容 SHA-256（64 位小写十六进制）"
    )
    approve.add_argument("--reason", default=None)
    approve.add_argument("--confirm", action="store_true")

    reject = subparsers.add_parser("reject", help="拒绝待审核版本")
    reject.add_argument("version_id")
    reject.add_argument(
        "--sha256", required=True, help="期望的内容 SHA-256（64 位小写十六进制）"
    )
    reject.add_argument("--reason", required=True)
    reject.add_argument("--confirm", action="store_true")

    suspend = subparsers.add_parser("suspend", help="下架已发布资源")
    suspend.add_argument("slug")
    suspend.add_argument("--version-id", required=True, help="当前已发布版本 ID")
    suspend.add_argument("--reason", required=True)
    suspend.add_argument("--confirm", action="store_true")
    return parser


def parser_mentions_token(parser: argparse.ArgumentParser | None = None) -> bool:
    target = parser or build_parser()
    pending: list[argparse.ArgumentParser] = [target]
    while pending:
        current = pending.pop()
        for action in current._actions:
            dest = action.dest or ""
            if _TOKEN_KEY.search(dest):
                return True
            if any(_TOKEN_KEY.search(option) for option in action.option_strings):
                return True
            if isinstance(action, argparse._SubParsersAction):
                pending.extend(action.choices.values())
    return False


def main(
    argv: Sequence[str] | None = None,
    *,
    urlopen: Callable[..., Any] | None = None,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        endpoint = _require_local_endpoint(args.endpoint)
        opener = urlopen or _build_urlopen()
        output = _dispatch(args, endpoint=endpoint, urlopen=opener)
        if output:
            stdout.write(sanitize_terminal(output))
            if not output.endswith("\n"):
                stdout.write("\n")
        return 0
    except ReviewCliError as exc:
        stderr.write(sanitize_terminal(exc.message) + "\n")
        return exc.exit_code
    except (OSError, ValueError):
        stderr.write("审核工具无法处理本机响应，请检查服务状态\n")
        return 1


def _dispatch(
    args: argparse.Namespace, *, endpoint: str, urlopen: Callable[..., Any]
) -> str:
    if args.command == "queue":
        body = _request(
            endpoint, "GET", "/api/resource-marketplace/review-queue", urlopen=urlopen
        )
        items = body.get("items") if isinstance(body, dict) else None
        if not isinstance(items, list):
            raise ReviewCliError("审核队列响应无效")
        if not items:
            return "审核队列为空"
        blocks = [format_submission(item) for item in items if isinstance(item, dict)]
        return "\n\n".join(block for block in blocks if block)

    if args.command == "show":
        version_id = _require_version_id(args.version_id)
        body = _request(
            endpoint,
            "GET",
            f"/api/resource-marketplace/review-queue/{version_id}",
            urlopen=urlopen,
        )
        if not isinstance(body, dict):
            raise ReviewCliError("审核详情响应无效")
        return format_submission(body, include_content=True)

    if args.command in {"approve", "reject"}:
        _require_confirm(args.confirm)
        version_id = _require_version_id(args.version_id)
        digest = _require_sha256(args.sha256)
        reason = _normalize_reason(
            args.reason,
            required=(args.command == "reject"),
        )
        payload: dict[str, Any] = {
            "decision": args.command,
            "expected_sha256": digest,
        }
        if reason is not None:
            payload["reason"] = reason
        body = _request(
            endpoint,
            "POST",
            f"/api/resource-marketplace/reviews/{version_id}",
            payload=payload,
            urlopen=urlopen,
        )
        if not isinstance(body, dict):
            raise ReviewCliError("审核结果响应无效")
        return format_submission(body)

    if args.command == "suspend":
        _require_confirm(args.confirm)
        slug = _require_slug(args.slug)
        version_id = _require_version_id(args.version_id)
        reason = _normalize_reason(args.reason, required=True)
        if reason is None:
            raise ReviewCliError("下架必须填写原因", exit_code=2)
        body = _request(
            endpoint,
            "POST",
            f"/api/resource-marketplace/skills/{slug}/suspend",
            payload={
                "expected_version_id": version_id,
                "reason": reason,
            },
            urlopen=urlopen,
        )
        if not isinstance(body, dict):
            raise ReviewCliError("下架结果响应无效")
        return format_submission(body)

    raise ReviewCliError("未知命令", exit_code=2)


def _require_local_endpoint(value: str) -> str:
    endpoint = value.strip().rstrip("/")
    if not is_local_desktop_endpoint(endpoint):
        raise ReviewCliError(
            "审核工具只能连接本机桌面 API，例如 http://127.0.0.1:8020",
            exit_code=2,
        )
    return endpoint


def _require_confirm(confirmed: bool) -> None:
    if not confirmed:
        raise ReviewCliError("变更操作需要 --confirm", exit_code=2)


def _require_version_id(value: str) -> str:
    text = value.strip()
    if not _VERSION_ID_PATTERN.fullmatch(text):
        raise ReviewCliError("版本标识格式无效", exit_code=2)
    return str(UUID(text))


def _require_sha256(value: str) -> str:
    if not _SHA256_PATTERN.fullmatch(value):
        raise ReviewCliError("内容摘要必须是 64 位小写十六进制", exit_code=2)
    return value


def _require_slug(value: str) -> str:
    if not _SLUG_PATTERN.fullmatch(value):
        raise ReviewCliError("Skill 标识格式无效", exit_code=2)
    return value


def _normalize_reason(value: str | None, *, required: bool) -> str | None:
    text = value.strip() if isinstance(value, str) else ""
    if required and not text:
        raise ReviewCliError("必须填写原因", exit_code=2)
    if len(text) > 1000:
        raise ReviewCliError("原因不能超过 1000 字", exit_code=2)
    return text or None


def _render_value(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, str):
        return value
    return None


def _request(
    endpoint: str,
    method: str,
    path: str,
    *,
    payload: dict[str, Any] | None = None,
    urlopen: Callable[..., Any],
) -> Any:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{endpoint}{path}",
        data=data,
        method=method,
        headers={
            "Accept": "application/json",
            "User-Agent": "DeterminFlow-Marketplace-Review/local",
        },
    )
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urlopen(request, timeout=15) as response:
            raw = response.read()
            status = int(getattr(response, "status", 200))
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        status = int(exc.code)
    except urllib.error.URLError as exc:
        raise ReviewCliError("无法连接本机桌面 API，请确认桌面客户端已启动") from exc
    body = _decode_body(raw)
    if 300 <= status < 400:
        raise ReviewCliError("拒绝跟随非本机重定向", exit_code=2)
    if status >= 400:
        raise ReviewCliError(_safe_error_message(status, body))
    return body


def _decode_body(raw: bytes) -> Any:
    if not raw:
        return {}
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReviewCliError("本机桌面 API 返回了无效响应") from exc


def _safe_error_message(status: int, body: Any) -> str:
    if status == 401:
        return "请先在桌面客户端登录资源广场"
    if status == 404:
        return "本机桌面 API 不可用或对象不存在"
    message = _extract_message(body)
    if status == 403:
        return "当前账号没有审核权限，或请求并非来自本机"
    if status == 409:
        return "审核状态或版本已变化，请刷新后重试"
    return message or "本机桌面 API 请求失败"


def _extract_message(body: Any) -> str | None:
    if not isinstance(body, dict):
        return None
    detail = body.get("detail")
    if isinstance(detail, dict):
        nested = detail.get("message")
        if isinstance(nested, str) and nested.strip() and not _TOKEN_KEY.search(nested):
            return nested.strip()
    if isinstance(detail, str) and detail.strip() and not _TOKEN_KEY.search(detail):
        return detail.strip()
    message = body.get("message")
    if isinstance(message, str) and message.strip() and not _TOKEN_KEY.search(message):
        return message.strip()
    return None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _build_urlopen() -> Callable[..., Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
    return opener.open


if __name__ == "__main__":
    raise SystemExit(main())
