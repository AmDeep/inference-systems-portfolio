"""Cooldown-aware queue scaler policy with drain recommendations."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ScaleDecision:
    current: int
    desired: int
    action: str
    drain: int = 0


class QueueAutoscaler:
    def __init__(
        self,
        min_replicas: int = 0,
        max_replicas: int = 20,
        target_queued_tokens: int = 4096,
        scale_up_cooldown_s: float = 5,
        scale_down_cooldown_s: float = 30,
    ):
        if (
            min_replicas < 0
            or max_replicas < max(1, min_replicas)
            or target_queued_tokens < 1
            or scale_up_cooldown_s < 0
            or scale_down_cooldown_s < 0
        ):
            raise ValueError("invalid replica bounds or queue target")
        self.min_replicas = min_replicas
        self.max_replicas = max_replicas
        self.target = target_queued_tokens
        self.up_cooldown = scale_up_cooldown_s
        self.down_cooldown = scale_down_cooldown_s
        self.last_up = float("-inf")
        self.last_down = float("-inf")

    def observe(self, now_s: float, queued_tokens: int, replicas: int) -> ScaleDecision:
        if now_s < 0 or queued_tokens < 0 or not self.min_replicas <= replicas <= self.max_replicas:
            raise ValueError("invalid time, queue size, or replica count")
        desired = min(self.max_replicas, max(self.min_replicas, math.ceil(queued_tokens / self.target)))
        if desired > replicas and now_s - self.last_up >= self.up_cooldown:
            self.last_up = now_s
            return ScaleDecision(replicas, desired, "scale_up")
        if desired < replicas and now_s - self.last_down >= self.down_cooldown:
            self.last_down = now_s
            return ScaleDecision(replicas, desired, "drain", replicas - desired)
        return ScaleDecision(replicas, replicas, "hold")
