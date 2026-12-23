"""Cost-aware routing and tenant-isolated cache prototypes."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RequestFeatures:
    prompt_tokens: int
    max_output_tokens: int
    tool_calls: int = 0
    complexity: float = 0.0


@dataclass(frozen=True)
class ModelTier:
    name: str
    cost_per_1k_tokens: float


class ComplexityRouter:
    def __init__(self, small: ModelTier, large: ModelTier, complexity_threshold: float = 0.6):
        if small.cost_per_1k_tokens <= 0 or large.cost_per_1k_tokens <= 0:
            raise ValueError("model costs must be positive")
        self.small = small
        self.large = large
        self.threshold = complexity_threshold

    def route(self, request: RequestFeatures, budget: float | None = None) -> dict[str, object]:
        if (
            request.prompt_tokens < 0
            or request.max_output_tokens < 0
            or request.tool_calls < 0
            or not math.isfinite(request.complexity)
            or (budget is not None and (not math.isfinite(budget) or budget < 0))
        ):
            raise ValueError("request sizes cannot be negative")
        total = request.prompt_tokens + request.max_output_tokens
        tier = self.large if request.complexity >= self.threshold or request.tool_calls else self.small
        estimate = total / 1000 * tier.cost_per_1k_tokens
        if budget is not None and estimate > budget:
            alternative = self.small if tier == self.large else self.large
            alternative_cost = total / 1000 * alternative.cost_per_1k_tokens
            if alternative_cost > budget:
                return {"model": None, "estimated_cost": estimate, "reason": "budget_exceeded"}
            tier, estimate = alternative, alternative_cost
        return {"model": tier.name, "estimated_cost": estimate, "reason": "complexity" if tier == self.large else "efficient"}


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class TenantSemanticCache:
    """Lexical-overlap cache prototype; keys are isolated by tenant."""

    def __init__(self, threshold: float = 0.8):
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = threshold
        self.entries: dict[str, list[tuple[str, str, set[str]]]] = {}

    def put(self, tenant: str, query: str, answer: str) -> None:
        if not tenant or not query:
            raise ValueError("tenant and query must be non-empty")
        words = _words(query)
        self.entries.setdefault(tenant, []).append((query, answer, words))

    def get(self, tenant: str, query: str) -> str | None:
        words = _words(query)
        best: tuple[float, str] | None = None
        for _, answer, cached_words in self.entries.get(tenant, []):
            union = words | cached_words
            similarity = len(words & cached_words) / len(union) if union else 1.0
            if similarity >= self.threshold and (best is None or similarity > best[0]):
                best = (similarity, answer)
        return best[1] if best else None
