"""按声明来源登记运行时，实时查询 Plugin 提供方的状态。"""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

from src.extension_api import (
    APPROVAL_REQUESTS,
    HISTORY_DF_OWNED,
    HISTORY_REWIND,
    METERING_PER_CALL,
    PROMPT_APPEND,
    RECOVERY_STRICT,
    SESSION_FORK,
    SESSION_RESUME,
    SESSION_RUNTIME_CAPABILITIES,
    SUBAGENTS_DISABLE,
    TERMINAL_TAKEOVER,
    TOOLS_IMAGES,
    TOOLS_INJECT,
    TURN_INTERRUPT,
    TURN_STEER,
    SessionRuntimeDeclaration,
)
from src.session_runtime.model_resolution import RUNTIME_NATIVE, validate_cli_name

logger = logging.getLogger(__name__)

_NATIVE_RUNTIME = SessionRuntimeDeclaration(
    kind=RUNTIME_NATIVE,
    label="DF 原生",
    usage_accounting="metered",
    capabilities=frozenset({
        PROMPT_APPEND, TOOLS_INJECT, SUBAGENTS_DISABLE, APPROVAL_REQUESTS, TURN_INTERRUPT, TURN_STEER,
        SESSION_RESUME, SESSION_FORK, HISTORY_DF_OWNED, HISTORY_REWIND, METERING_PER_CALL, RECOVERY_STRICT,
        TOOLS_IMAGES,
    }),
)


@dataclass(frozen=True)
class RegisteredRuntime:
    declaration: SessionRuntimeDeclaration
    plugin_id: str | None


class SessionRuntimeRegistry:
    def __init__(self, *, owner_is_running: Callable[[str], bool] | None = None) -> None:
        self._owner_is_running = owner_is_running
        self._revoked_owners: set[str] = set()
        self._entries: dict[str, RegisteredRuntime] = {}
        self._register(None, (_NATIVE_RUNTIME,))

    def register_plugin(self, plugin_id: str, declarations: Iterable[SessionRuntimeDeclaration]) -> None:
        self._register(plugin_id, declarations)

    def _register(self, plugin_id: str | None, declarations: Iterable[SessionRuntimeDeclaration]) -> None:
        # 同一个 Plugin 的声明在全部校验成功后才可见。
        entries = dict(self._entries)
        cli_names = {entry.declaration.cli for entry in entries.values() if entry.declaration.cli}
        for declaration in declarations:
            if declaration.kind in entries:
                raise ValueError(f"运行时类型重复: {declaration.kind}")
            if declaration.cli and declaration.cli in cli_names:
                raise ValueError(f"运行时 cli 重复: {declaration.cli}")
            self._validate(declaration, plugin_id)
            unknown = declaration.capabilities - SESSION_RUNTIME_CAPABILITIES
            if unknown:
                logger.warning("运行时 %s 忽略未知能力: %s", declaration.kind, ", ".join(sorted(unknown)))
            declaration = replace(declaration, capabilities=frozenset(
                declaration.capabilities & SESSION_RUNTIME_CAPABILITIES,
            ))
            entries[declaration.kind] = RegisteredRuntime(declaration, plugin_id)
            if declaration.cli:
                cli_names.add(declaration.cli)
        self._entries = entries

    @staticmethod
    def _validate(declaration: SessionRuntimeDeclaration, plugin_id: str | None) -> None:
        if not declaration.label.strip() or declaration.usage_accounting not in {"metered", "subscription"}:
            raise ValueError(f"运行时显示名或计量方式无效: {declaration.kind}")
        execution = declaration.execution
        if execution is None:
            if plugin_id is not None or declaration.cli is not None:
                raise ValueError(f"运行时 {declaration.kind} 必须提供委托执行接口")
            return
        cli = validate_cli_name(declaration.cli)
        if not cli or cli != declaration.cli or declaration.kind != f"cli_{cli}":
            raise ValueError(f"运行时类型必须与 cli 匹配: {declaration.kind}")
        required = {
            "create": execution.create,
            "run_turn": getattr(execution.create, "run_turn", None),
            "close": getattr(execution.create, "close", None),
            "probe": execution.probe,
        }
        if TURN_INTERRUPT in declaration.capabilities:
            required["interrupt"] = getattr(execution.create, "interrupt", None)
        if TERMINAL_TAKEOVER in declaration.capabilities:
            required["takeover"] = execution.takeover
        for name, callback in required.items():
            if not callable(callback):
                raise ValueError(f"运行时 {declaration.kind} 缺少 {name} 接口")

    def get(self, kind: str) -> RegisteredRuntime | None:
        return self._entries.get(kind)

    def kinds(self) -> tuple[str, ...]:
        return tuple(self._entries)

    def revoke_plugin(self, plugin_id: str) -> None:
        # 停用先清理资源、后更新状态。登记仍用于描述，执行权限立即收回。
        self._revoked_owners.add(plugin_id)

    def unavailable_reason(self, kind: str) -> str | None:
        entry = self.get(kind)
        if entry is None:
            return f"会话运行时未登记：{kind}"
        if entry.plugin_id in self._revoked_owners:
            return f"提供运行时的 Plugin 已停用：{entry.plugin_id}"
        if entry.plugin_id is not None and (
            self._owner_is_running is None or not self._owner_is_running(entry.plugin_id)
        ):
            return f"提供运行时的 Plugin 未运行：{entry.plugin_id}"
        return None


_BUILTINS = SessionRuntimeRegistry()


def get_session_runtime_registry(extension_manager=None) -> SessionRuntimeRegistry:
    return getattr(extension_manager, "session_runtime_registry", _BUILTINS)
