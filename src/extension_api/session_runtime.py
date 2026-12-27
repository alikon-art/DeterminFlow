"""面向扩展的委托会话宿主契约。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal, Protocol, TypedDict


class CliRuntimeError(RuntimeError):
    """委托运行时失败，code 由 Core 映射到公开错误码。"""

    code = "session_failed"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        if code:
            self.code = code


class CliProviderError(CliRuntimeError):
    """厂商失败，例如登录失效、限流或服务不可用。"""

    provider_error = True

    def __init__(self, message: str, *, code: str, status_code: int | None = None) -> None:
        super().__init__(message, code=code)
        self.status_code = status_code


class CliQuotaExhausted(CliProviderError):
    """订阅额度耗尽，可附带额度窗口的重置时间。"""

    code = "quota_exhausted"

    def __init__(self, message: str, *, resets_at: str | int | float | None = None) -> None:
        super().__init__(message, code="quota_exhausted", status_code=429)
        self.resets_at = resets_at


SubscriptionQuotaStatus = Literal["allowed", "allowed_warning", "rejected"]
SubscriptionQuotaWindow = Literal["five_hour", "seven_day", "seven_day_opus", "seven_day_sonnet", "overage"]


class SubscriptionQuota(TypedDict, total=False):
    """订阅额度报告，可只提供状态。兼容仅带窗口或重置时间的报告。"""

    status: SubscriptionQuotaStatus
    rate_limit_type: SubscriptionQuotaWindow
    resets_at: str | int | float


@dataclass(frozen=True)
class SessionRuntimeStart:
    """挂接时提供的会话和模型快照，配置字典独立于 Core 中的对象。"""

    session_id: str
    session_type: str
    parent_id: str | None
    agent_type: str
    workspace_path: str
    task_description: str
    model_name: str
    model_params: dict[str, Any]
    max_turns: int | None
    external_session_id: str | None
    provider: dict[str, str]  # 字典包含 cli、cli_path、provider_id


class SessionRuntimeHost(Protocol):
    """供单个委托运行时实例调用的 Core 服务。"""

    def system_prompt(self) -> dict[str, str]:
        """返回 mode 和 text，目前只支持 append。"""
        ...

    def bridge_launch(self) -> dict[str, Any]:
        """每次启动前调用，返回 MCP 服务的 name、command、args、env。"""
        ...

    def report_connected(self, connected: bool) -> None:
        """连接成功时报告 True，启动失败、断开和关闭时立即报告 False。"""
        ...

    def write_private_file(self, name: str, content: str) -> str:
        """写入会话启动目录中的 0600 文件并返回路径。"""
        ...

    async def append_projection(self, message: dict[str, Any]) -> None:
        """追加展示消息。助手消息含 type=assistant、content，可带 reasoning_content 和 tool_calls。

        tool_calls 的每项含 id、name、args。工具消息含 type=tool、content、name、
        tool_call_id 和 tool_status（completed 或 failed）。
        """
        ...

    async def remember_provider_turn_id(self, turn_id: str) -> None:
        """将厂商轮次 ID 关联到当前用户消息。"""
        ...

    async def emit(self, event: dict[str, Any]) -> None:
        """发布 token、reasoning_token、tool_call_delta、tool_start 或 tool_end。

        Core 填写 session_id。开始、结束及用量事件由 Core 统一发出。
        """
        ...

    async def record_usage(self, tokens: dict[str, int], *, quota: SubscriptionQuota | None = None) -> None:
        """记录本轮用量或额度窗口。只报额度时传空 tokens，不增加模型调用次数。"""
        ...

    async def remember_external_session_id(self, external_id: str) -> None:
        """保存厂商会话 ID，使后续可恢复同一会话。"""
        ...

    async def report_title(self, title: str) -> None:
        """报告 CLI 自己给会话起的名称，随时可报，改名后再报一次。用户自己起的标题优先。"""
        ...

    async def request_approval(self, tool_name: str, summary: str) -> dict[str, str]:
        """返回 status（approved、rejected 或 timeout）和 reason。"""
        ...

    def abort_requested(self) -> bool:
        """读取 Core 是否请求中止本轮。"""
        ...


PROMPT_APPEND = "prompt.append"
TOOLS_INJECT = "tools.inject"
TOOLS_IMAGES = "tools.images"  # 能接收工具返回的图片
SUBAGENTS_DISABLE = "subagents.disable"
APPROVAL_REQUESTS = "approval.requests"
TURN_INTERRUPT = "turn.interrupt"
TURN_STEER = "turn.steer"
SESSION_RESUME = "session.resume"
TERMINAL_TAKEOVER = "terminal.takeover"
SESSION_FORK = "session.fork"
HISTORY_DF_OWNED = "history.df_owned"
HISTORY_REWIND = "history.rewind"
METERING_PER_CALL = "metering.per_call"
RECOVERY_STRICT = "recovery.strict"

SESSION_RUNTIME_CAPABILITIES = frozenset({
    PROMPT_APPEND, TOOLS_INJECT, SUBAGENTS_DISABLE, APPROVAL_REQUESTS, TURN_INTERRUPT, TURN_STEER,
    SESSION_RESUME, TERMINAL_TAKEOVER, SESSION_FORK, HISTORY_DF_OWNED, HISTORY_REWIND,
    METERING_PER_CALL, RECOVERY_STRICT, TOOLS_IMAGES,
})


class SessionRuntimeInstance(Protocol):
    """委托执行实例，实现执行与关闭，可额外提供 interrupt()。"""

    async def run_turn(self, content: str) -> str: ...

    async def close(self) -> None:
        """幂等地关闭进程，可与被取消的 run_turn 的退出清理并行。"""
        ...


@dataclass(frozen=True)
class DelegatedSessionRuntime:
    """create 是接收 (host, startup) 的实例类型，构造时不启动进程。

    使用实例类型可以在登记时检查方法，不运行构造函数。
    probe 接收 Provider 配置及模型名。takeover 接收外部会话 ID、工作目录及 Provider 配置。
    """

    create: type[SessionRuntimeInstance]
    probe: Callable[[dict[str, str], str], Awaitable[dict[str, Any]]]
    takeover: Callable[[str, str, dict[str, str]], dict[str, Any] | None] | None = None
    inspect: Callable[[dict[str, str], bool], Awaitable[dict[str, Any]]] | None = None


@dataclass(frozen=True)
class SessionRuntimeDeclaration:
    """运行时声明。提供方由 Core 根据声明来源记录。"""

    kind: str
    label: str
    capabilities: frozenset[str]
    usage_accounting: Literal["metered", "subscription"]
    cli: str | None = None
    execution: DelegatedSessionRuntime | None = None
    executables: tuple[str, ...] = ()
    model_discovery: bool = False
    bridge_tool_timeout_seconds: int | None = None
