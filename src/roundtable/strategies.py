"""圆桌会议可插拔发言调度策略。"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

logger = logging.getLogger("roundtable")


class SpeakerStrategy(ABC):
    """
    发言调度策略的抽象基类。

    Phase 1 的 TurnController 硬编码了 round_robin 逻辑，
    Phase 2 将其抽象为可插拔策略，支持多种调度方式。
    """

    @abstractmethod
    def next_speaker(
        self,
        seats: list[Seat],
        transcript: list[TranscriptEntry],
        current_round: int,
        max_rounds: int,
        **kwargs,
    ) -> Seat | None:
        """
        选择下一个发言者。

        Returns:
            下一个应该发言的 Seat，如果讨论应结束则返回 None
        """
        ...

    @abstractmethod
    def advance(self) -> None:
        """标记当前发言者已完成发言"""
        ...

    @abstractmethod
    def should_end(self) -> bool:
        """判断讨论是否应结束"""
        ...

    @abstractmethod
    def is_round_end(self) -> bool:
        """判断当前轮次是否结束"""
        ...

    @abstractmethod
    def get_current_round(self) -> int:
        """获取当前轮次"""
        ...

    def get_current_speaker(self, seats: list[Seat]) -> Seat | None:
        """返回当前正在发言（或即将发言）的 Seat，无则返回 None。

        默认实现返回 None；各策略子类覆盖此方法。
        """
        return None

    @abstractmethod
    def to_dict(self) -> dict:
        """序列化"""
        ...

    @property
    def strategy_name(self) -> str:
        """策略名称标识"""
        return "base"


class RoundRobinStrategy(SpeakerStrategy):
    """
    轮询策略（Phase 1 的 TurnController 逻辑提取）。

    按固定顺序循环，每个 Seat 发言一次为一轮。
    达到 max_rounds 自动结束。

    完全兼容 Phase 1 行为。
    """

    def __init__(self, seat_count: int, max_rounds: int = 3):
        self._seat_count = seat_count
        self._max_rounds = max_rounds
        self._current_round: int = 1
        self._speaker_index: int = 0
        self._finished: bool = False

    def next_speaker(
        self,
        seats: list[Seat],
        transcript: list[TranscriptEntry],
        current_round: int,
        max_rounds: int,
        **kwargs,
    ) -> Seat | None:
        if self._finished:
            return None
        if not seats:
            self._finished = True
            return None

        if self._speaker_index >= len(seats):
            if self._current_round >= self._max_rounds:
                self._finished = True
                return None
            self._current_round += 1
            self._speaker_index = 0

        return seats[self._speaker_index]

    def advance(self) -> None:
        self._speaker_index += 1

    def should_end(self) -> bool:
        return self._finished

    def is_round_end(self) -> bool:
        return self._speaker_index >= self._seat_count

    def get_current_round(self) -> int:
        return self._current_round

    def get_current_speaker(self, seats: list[Seat]) -> Seat | None:
        if self._finished or not seats:
            return None
        if self._speaker_index < len(seats):
            return seats[self._speaker_index]
        return None

    @property
    def strategy_name(self) -> str:
        return "round_robin"

    def to_dict(self) -> dict:
        return {
            "strategy": "round_robin",
            "max_rounds": self._max_rounds,
            "current_round": self._current_round,
            "speaker_index": self._speaker_index,
            "finished": self._finished,
        }

    @classmethod
    def from_dict(cls, data: dict, seat_count: int) -> "RoundRobinStrategy":
        s = cls(seat_count=seat_count, max_rounds=data.get("max_rounds", 3))
        s._current_round = data.get("current_round", 1)
        s._speaker_index = data.get("speaker_index", 0)
        s._finished = data.get("finished", False)
        return s


class ModeratorDecidesStrategy(SpeakerStrategy):
    """
    Moderator 决策策略（Phase 2 新增）。

    Moderator（LLM 驱动）决定下一位发言者、是否结束讨论、是否需要总结。
    该策略本身只维护状态，实际 LLM 调用由 RoundtableRunner 驱动。

    工作流程：
    1. Runner 调用 next_speaker()，如果有 pending 决策则返回对应 Seat
    2. 如果没有 pending 决策，返回 None 并标记 needs_moderator_decision=True
    3. Runner 检测到 needs_moderator_decision，调用 Moderator LLM 做决策
    4. Runner 将决策结果写入 set_decision()
    5. Runner 再次调用 next_speaker() 获取决策出的 Seat
    """

    def __init__(self, seat_count: int, max_rounds: int = 3):
        self._seat_count = seat_count
        self._max_rounds = max_rounds
        self._current_round: int = 1
        self._speakers_this_round: list[str] = []  # 本轮已发言的 seat_id
        self._finished: bool = False

        # Moderator 决策状态
        self._pending_speaker_id: str | None = None
        self._current_speaker_id: str | None = None  # 当前正在发言的 seat_id
        self.needs_moderator_decision: bool = True
        self._should_conclude: bool = False

    def next_speaker(
        self,
        seats: list[Seat],
        transcript: list[TranscriptEntry],
        current_round: int,
        max_rounds: int,
        **kwargs,
    ) -> Seat | None:
        if self._finished or self._should_conclude:
            return None
        if not seats:
            self._finished = True
            return None

        # 如果有 pending 决策，返回对应 Seat
        if self._pending_speaker_id:
            for seat in seats:
                if seat.seat_id == self._pending_speaker_id:
                    self._current_speaker_id = self._pending_speaker_id
                    self._pending_speaker_id = None
                    return seat
            # 未找到对应 Seat，清除 pending
            self._pending_speaker_id = None

        # 需要 Moderator 做决策
        self.needs_moderator_decision = True
        return None

    def set_decision(
        self,
        speaker_id: str | None = None,
        should_conclude: bool = False,
        new_round: bool = False,
    ) -> None:
        """
        接收 Moderator 的决策结果。

        Args:
            speaker_id: 下一位发言者的 seat_id
            should_conclude: 是否结束讨论
            new_round: 是否开始新一轮
        """
        self.needs_moderator_decision = False

        if should_conclude:
            self._should_conclude = True
            self._finished = True
            return

        if new_round:
            if self._current_round >= self._max_rounds:
                self._finished = True
                return
            self._current_round += 1
            self._speakers_this_round = []

        if speaker_id:
            self._pending_speaker_id = speaker_id

    def advance(self) -> None:
        # 记录本轮已发言者
        if self._current_speaker_id is not None:
            self._speakers_this_round.append(self._current_speaker_id)
            self._current_speaker_id = None
        self.needs_moderator_decision = True

    def should_end(self) -> bool:
        return self._finished

    def is_round_end(self) -> bool:
        return False  # Moderator 策略不基于固定轮次

    def get_current_round(self) -> int:
        return self._current_round

    def get_current_speaker(self, seats: list[Seat]) -> Seat | None:
        if self._current_speaker_id is None:
            return None
        for seat in seats:
            if seat.seat_id == self._current_speaker_id:
                return seat
        return None

    @property
    def strategy_name(self) -> str:
        return "moderator_decides"

    def to_dict(self) -> dict:
        return {
            "strategy": "moderator_decides",
            "max_rounds": self._max_rounds,
            "current_round": self._current_round,
            "speakers_this_round": self._speakers_this_round,
            "finished": self._finished,
            "pending_speaker_id": self._pending_speaker_id,
            "current_speaker_id": self._current_speaker_id,
            "should_conclude": self._should_conclude,
        }

    @classmethod
    def from_dict(cls, data: dict, seat_count: int) -> "ModeratorDecidesStrategy":
        s = cls(seat_count=seat_count, max_rounds=data.get("max_rounds", 3))
        s._current_round = data.get("current_round", 1)
        s._speakers_this_round = data.get("speakers_this_round", [])
        s._finished = data.get("finished", False)
        s._pending_speaker_id = data.get("pending_speaker_id")
        s._current_speaker_id = data.get("current_speaker_id")
        s._should_conclude = data.get("should_conclude", False)
        return s


# ============================================================
# 策略工厂
# ============================================================

def create_strategy(
    strategy_name: str,
    seat_count: int,
    max_rounds: int = 3,
) -> SpeakerStrategy:
    """
    策略工厂：根据名称创建对应的调度策略。

    Args:
        strategy_name: 策略名称 ("round_robin" | "moderator_decides")
        seat_count: 席位总数
        max_rounds: 最大轮次
    """
    strategies = {
        "round_robin": lambda: RoundRobinStrategy(seat_count, max_rounds),
        "moderator_decides": lambda: ModeratorDecidesStrategy(seat_count, max_rounds),
    }

    factory = strategies.get(strategy_name)
    if not factory:
        logger.warning(f"未知策略 {strategy_name}，回退到 round_robin")
        return RoundRobinStrategy(seat_count, max_rounds)

    return factory()


def restore_strategy(data: dict, seat_count: int) -> SpeakerStrategy:
    """从序列化数据恢复策略实例"""
    strategy_name = data.get("strategy", "round_robin")
    if strategy_name == "moderator_decides":
        return ModeratorDecidesStrategy.from_dict(data, seat_count)
    return RoundRobinStrategy.from_dict(data, seat_count)
