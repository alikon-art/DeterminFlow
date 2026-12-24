"""Per-workflow-task execution budget: schema, persistence, atomic reservation."""

from __future__ import annotations

import asyncio
import logging
from copy import deepcopy
from typing import Any, Awaitable, Callable
from uuid import uuid4

from src.core.task_execution_budget import (
    TASK_EXECUTION_BUDGET_SCHEMA,
    ProviderCallReservation,
    TaskExecutionBudgetExhaustedError,
    TaskExecutionBudgetPersistenceError,
    UsageObservation,
    current_model_output_cap,
    estimate_provider_input,
    reject_unsupported_budget_call,
    reset_active_execution_budget,
    set_active_execution_budget,
)
from src.token_calibration.collector import model_id_of
from src.workflow.task_overrides import TaskOverrideValidationError

logger = logging.getLogger(__name__)

EXECUTION_BUDGET_INVALID = "workflow_execution_budget_invalid"
LIMIT_FIELDS = (
    "max_calls",
    "max_prompt_tokens",
    "max_completion_tokens",
    "max_total_tokens",
    "max_input_tokens_per_call",
    "max_output_tokens_per_call",
)
CONSUMED_FIELDS = (
    "calls",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
)
ALLOWED_CREATE_KEYS = frozenset({"schema", "limits"})
ALLOWED_LIMIT_KEYS = frozenset(LIMIT_FIELDS)


def _invalid(message: str) -> TaskOverrideValidationError:
    return TaskOverrideValidationError(EXECUTION_BUDGET_INVALID, message)


def _require_non_negative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _invalid(f"execution_budget.limits.{field} 必须是大于等于 0 的整数")
    if value < 0:
        raise _invalid(f"execution_budget.limits.{field} 必须是大于等于 0 的整数")
    return value


def _zero_consumed() -> dict[str, int]:
    return {key: 0 for key in CONSUMED_FIELDS}


def _normalize_consumed(raw: Any) -> dict[str, int]:
    if not isinstance(raw, dict) or set(raw) != set(CONSUMED_FIELDS):
        raise _invalid("执行预算用量快照不完整，拒绝恢复执行")
    consumed = {}
    for key in CONSUMED_FIELDS:
        value = raw[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise _invalid(f"执行预算用量 {key} 无效，拒绝恢复执行")
        consumed[key] = value
    if consumed["total_tokens"] < consumed["prompt_tokens"] + consumed["completion_tokens"]:
        raise _invalid("执行预算总用量小于输入与输出之和，拒绝恢复执行")
    return consumed


def _normalize_limits(raw: Any) -> dict[str, int]:
    if not isinstance(raw, dict):
        raise _invalid("execution_budget.limits 必须是对象")
    unknown = set(raw) - ALLOWED_LIMIT_KEYS
    if unknown:
        raise _invalid(
            "execution_budget.limits 含未知字段: " + ", ".join(sorted(unknown))
        )
    limits: dict[str, int] = {}
    for field in LIMIT_FIELDS:
        if field not in raw or raw[field] is None:
            continue
        limits[field] = _require_non_negative_int(raw[field], field)
    return limits


def parse_execution_budget(raw: Any) -> dict[str, Any] | None:
    """Validate the trusted create_task contract. None/empty means disabled."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise _invalid("execution_budget 必须是对象")
    unknown = set(raw) - ALLOWED_CREATE_KEYS
    if unknown:
        raise _invalid(
            "execution_budget 含未知字段: " + ", ".join(sorted(unknown))
        )
    if "consumed" in raw:
        raise _invalid("execution_budget 创建时不能携带 consumed")
    schema = raw.get("schema")
    if schema is not None and schema != TASK_EXECUTION_BUDGET_SCHEMA:
        raise _invalid(
            f"execution_budget.schema 必须是 {TASK_EXECUTION_BUDGET_SCHEMA}"
        )
    if "limits" not in raw or raw["limits"] is None:
        if schema is None and not raw:
            return None
        if list(raw.keys()) in ([], ["schema"]):
            return None
        raise _invalid("execution_budget.limits 缺失")
    limits = _normalize_limits(raw["limits"])
    if not limits:
        return None
    return {
        "schema": TASK_EXECUTION_BUDGET_SCHEMA,
        "limits": limits,
        "consumed": _zero_consumed(),
    }


def load_execution_budget_snapshot(raw: Any) -> dict[str, Any] | None:
    """Legacy absence is allowed; malformed persisted limits or usage fail closed."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != {"schema", "limits", "consumed"}:
        raise _invalid("执行预算快照不完整，拒绝恢复执行")
    if raw["schema"] != TASK_EXECUTION_BUDGET_SCHEMA:
        raise _invalid("执行预算快照版本未知，拒绝恢复执行")
    limits = _normalize_limits(raw["limits"])
    if len(limits) != len(raw["limits"]):
        raise _invalid("执行预算快照包含空上限，拒绝恢复执行")
    if not limits:
        raise _invalid("执行预算快照缺少上限，拒绝恢复执行")
    return {
        "schema": TASK_EXECUTION_BUDGET_SCHEMA,
        "limits": limits,
        "consumed": _normalize_consumed(raw.get("consumed")),
    }


def snapshot_execution_budget(state: dict[str, Any] | None) -> dict[str, Any] | None:
    return load_execution_budget_snapshot(state)


class WorkflowTaskExecutionBudget:
    """Atomic in-process ledger shared by every LLM call of one Workflow Task."""

    def __init__(
        self,
        snapshot: dict[str, Any],
        persist: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> None:
        loaded = load_execution_budget_snapshot(snapshot)
        if loaded is None:
            raise ValueError("execution_budget snapshot is missing limits")
        self._limits = dict(loaded["limits"])
        self._consumed = dict(loaded["consumed"])
        self._persist = persist
        self._lock = asyncio.Lock()
        self._open_reservations: set[str] = set()

    @property
    def snapshot(self) -> dict[str, Any]:
        return {
            "schema": TASK_EXECUTION_BUDGET_SCHEMA,
            "limits": dict(self._limits),
            "consumed": dict(self._consumed),
        }

    def remaining(self, field: str) -> int | None:
        limit = self._limits.get(field)
        if limit is None:
            return None
        consumed_key = {
            "max_calls": "calls",
            "max_prompt_tokens": "prompt_tokens",
            "max_completion_tokens": "completion_tokens",
            "max_total_tokens": "total_tokens",
        }[field]
        return max(0, limit - self._consumed[consumed_key])

    def _raise_exhausted(self, reason: str) -> None:
        raise TaskExecutionBudgetExhaustedError(reason)

    def _output_cap(self, reserved_prompt: int, llm: Any) -> int | None:
        caps: list[int] = []
        per_call = self._limits.get("max_output_tokens_per_call")
        if per_call is not None:
            caps.append(per_call)
        if "max_completion_tokens" in self._limits:
            caps.append(
                max(
                    0,
                    self._limits["max_completion_tokens"]
                    - self._consumed["completion_tokens"],
                )
            )
        if "max_total_tokens" in self._limits:
            caps.append(
                max(
                    0,
                    self._limits["max_total_tokens"]
                    - self._consumed["total_tokens"]
                    - reserved_prompt,
                )
            )
        if not caps:
            return None
        existing = current_model_output_cap(llm)
        if existing is not None:
            caps.append(existing)
        return min(caps)

    def _guard_before_reserve(
        self,
        *,
        estimated_prompt: int,
        output_cap: int | None,
    ) -> None:
        if "max_calls" in self._limits and self._consumed["calls"] >= self._limits["max_calls"]:
            self._raise_exhausted(
                f"已用调用 {self._consumed['calls']} 达到上限 {self._limits['max_calls']}"
            )
        per_input = self._limits.get("max_input_tokens_per_call")
        if per_input is not None and estimated_prompt > per_input:
            self._raise_exhausted(
                f"本调用保守输入 {estimated_prompt} 超过单次输入上限 {per_input}"
            )
        if "max_prompt_tokens" in self._limits:
            remaining = self._limits["max_prompt_tokens"] - self._consumed["prompt_tokens"]
            if estimated_prompt > remaining:
                self._raise_exhausted(
                    f"本调用保守输入 {estimated_prompt} 超过剩余 prompt {max(0, remaining)}"
                )
        if output_cap is not None and output_cap <= 0:
            self._raise_exhausted("剩余输出 Token 不足，无法再发起模型调用")
        reserved_completion = output_cap or 0
        reserved_total = estimated_prompt + reserved_completion
        if "max_completion_tokens" in self._limits:
            remaining = (
                self._limits["max_completion_tokens"]
                - self._consumed["completion_tokens"]
            )
            if reserved_completion > remaining:
                self._raise_exhausted(
                    f"本调用输出预留 {reserved_completion} 超过剩余 completion {max(0, remaining)}"
                )
        if "max_total_tokens" in self._limits:
            remaining = self._limits["max_total_tokens"] - self._consumed["total_tokens"]
            if reserved_total > remaining:
                self._raise_exhausted(
                    f"本调用预留 {reserved_total} 超过剩余 total {max(0, remaining)}"
                )

    async def reserve_provider_call(
        self,
        llm_input: Any,
        extra: dict[str, Any] | None = None,
        llm: Any = None,
    ) -> ProviderCallReservation:
        reject_unsupported_budget_call(llm, extra)
        estimate = estimate_provider_input(llm_input, extra, llm)
        estimated_prompt = estimate.tokens
        async with self._lock:
            output_cap = self._output_cap(estimated_prompt, llm)
            self._guard_before_reserve(
                estimated_prompt=estimated_prompt,
                output_cap=output_cap,
            )
            reserved_completion = output_cap or 0
            self._consumed["calls"] += 1
            self._consumed["prompt_tokens"] += estimated_prompt
            self._consumed["completion_tokens"] += reserved_completion
            self._consumed["total_tokens"] += estimated_prompt + reserved_completion
            reservation = ProviderCallReservation(
                reservation_id=uuid4().hex,
                calls=1,
                prompt_tokens=estimated_prompt,
                completion_tokens=reserved_completion,
                output_token_cap=output_cap,
                raw_prompt_tokens=estimate.raw_tokens,
                model=model_id_of(llm),
            )
            self._open_reservations.add(reservation.reservation_id)
            try:
                await self._persist_locked()
            except Exception:
                self._release_reservation(reservation)
                try:
                    await self._persist_locked()
                except Exception:
                    logger.exception(
                        "预留写入失败后，回写调用前预算快照再次失败"
                    )
                raise
            return reservation

    async def reconcile_provider_call(
        self,
        reservation: ProviderCallReservation,
        observation: UsageObservation,
        *,
        failed: bool,
        potentially_spent: bool,
    ) -> None:
        async with self._lock:
            if reservation.reservation_id not in self._open_reservations:
                return
            self._open_reservations.remove(reservation.reservation_id)
            if failed and not potentially_spent:
                self._release_reservation(reservation)
                await self._persist_reconcile_locked()
                return
            # A zero-only usage placeholder is not proof a dispatched request was free.
            if not any((observation.prompt_tokens, observation.completion_tokens, observation.total_tokens)):
                observation = UsageObservation()
            prompt = observation.prompt_tokens if observation.prompt_known else reservation.prompt_tokens
            completion = observation.completion_tokens if observation.completion_known else reservation.completion_tokens
            prompt_delta = prompt - reservation.prompt_tokens
            completion_delta = completion - reservation.completion_tokens
            self._consumed["prompt_tokens"] = max(
                0, self._consumed["prompt_tokens"] + prompt_delta
            )
            self._consumed["completion_tokens"] = max(
                0, self._consumed["completion_tokens"] + completion_delta
            )
            reserved_total = reservation.prompt_tokens + reservation.completion_tokens
            # Missing components retain their reservation, even when a provider
            # supplies an inconsistent or partial total_tokens value.
            total_delta = max(observation.total_tokens or 0, prompt + completion) - reserved_total
            self._consumed["total_tokens"] = max(
                0, self._consumed["total_tokens"] + total_delta
            )
            await self._persist_reconcile_locked()

    def _release_reservation(self, reservation: ProviderCallReservation) -> None:
        self._open_reservations.discard(reservation.reservation_id)
        self._consumed["calls"] = max(0, self._consumed["calls"] - reservation.calls)
        self._consumed["prompt_tokens"] = max(
            0, self._consumed["prompt_tokens"] - reservation.prompt_tokens
        )
        self._consumed["completion_tokens"] = max(
            0, self._consumed["completion_tokens"] - reservation.completion_tokens
        )
        self._consumed["total_tokens"] = max(
            0,
            self._consumed["total_tokens"]
            - reservation.prompt_tokens
            - reservation.completion_tokens,
        )

    async def _persist_locked(self) -> None:
        if self._persist is None:
            return
        await self._persist(self.snapshot)

    async def _persist_reconcile_locked(self) -> None:
        try:
            await self._persist_locked()
        except TaskExecutionBudgetPersistenceError:
            raise
        except Exception as exc:
            raise TaskExecutionBudgetPersistenceError(
                "预算核对结果无法写入任务快照，已保留已消耗额度并拒绝重试"
            ) from exc


def bind_task_execution_budget(
    task: Any,
    persist: Callable[[], Awaitable[None]] | None = None,
):
    """Activate the task budget for this asyncio context. Returns a reset token."""
    snapshot = getattr(task, "execution_budget", None)
    loaded = load_execution_budget_snapshot(snapshot)
    if loaded is None:
        return set_active_execution_budget(None)

    async def _persist_snapshot(updated: dict[str, Any]) -> None:
        task.execution_budget = deepcopy(updated)
        if persist is not None:
            await persist()

    controller = WorkflowTaskExecutionBudget(loaded, persist=_persist_snapshot)
    task.execution_budget = controller.snapshot
    return set_active_execution_budget(controller)


def reset_task_execution_budget(token) -> None:
    reset_active_execution_budget(token)
