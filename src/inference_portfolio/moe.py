"""Top-k mixture-of-experts routing and capacity accounting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Sequence


@dataclass(frozen=True)
class RoutePlan:
    assignments: tuple[tuple[int, ...], ...]
    loads: tuple[int, ...]
    capacity: int
    overflow: tuple[tuple[int, int], ...]


def route_top_k(scores: Sequence[Sequence[float]], top_k: int = 2, capacity_factor: float = 1.25) -> RoutePlan:
    """Assign each token to its top-k experts, recording capacity overflow."""
    if not scores or not scores[0]:
        raise ValueError("scores must contain tokens and experts")
    experts = len(scores[0])
    if any(len(row) != experts for row in scores):
        raise ValueError("all score rows must have the same number of experts")
    if not 1 <= top_k <= experts or capacity_factor <= 0:
        raise ValueError("invalid top_k or capacity_factor")
    capacity = max(1, math.ceil(len(scores) * top_k / experts * capacity_factor))
    assignments = tuple(
        tuple(sorted(range(experts), key=lambda expert: (-row[expert], expert))[:top_k])
        for row in scores
    )
    loads = [0] * experts
    overflow = []
    for token, selected in enumerate(assignments):
        for expert in selected:
            loads[expert] += 1
            if loads[expert] > capacity:
                overflow.append((token, expert))
    return RoutePlan(assignments, tuple(loads), capacity, tuple(overflow))
