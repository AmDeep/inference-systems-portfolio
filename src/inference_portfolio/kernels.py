"""Numerical reference implementations for fused inference kernels."""

from __future__ import annotations

import math
from collections.abc import Sequence


def rmsnorm(
    rows: Sequence[Sequence[float]],
    weight: Sequence[float],
    eps: float = 1e-6,
) -> list[list[float]]:
    """Apply row-wise RMSNorm using a straightforward Python reference."""
    if not weight or eps <= 0:
        raise ValueError("weight must be non-empty and eps must be positive")
    width = len(weight)
    result: list[list[float]] = []
    for row in rows:
        if len(row) != width:
            raise ValueError("every row must match the weight width")
        mean_square = sum(float(value) ** 2 for value in row) / width
        scale = 1.0 / math.sqrt(mean_square + eps)
        result.append([float(value) * scale * float(gain) for value, gain in zip(row, weight)])
    return result
