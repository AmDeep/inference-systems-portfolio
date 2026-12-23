"""Continuous batching, sliding-window math, and bounded utility execution."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable, Iterable, Sequence
from math import exp


class ContinuousBatcher:
    def __init__(self, max_active: int):
        if max_active < 1:
            raise ValueError("max_active must be positive")
        self.max_active = max_active
        self.pending: deque[tuple[str, int]] = deque()
        self.active: dict[str, int] = {}

    def submit(self, request_id: str, decode_tokens: int) -> None:
        if not request_id or decode_tokens < 1:
            raise ValueError("request id and positive decode length are required")
        self.pending.append((request_id, decode_tokens))

    def step(self) -> list[str]:
        while self.pending and len(self.active) < self.max_active:
            request_id, remaining = self.pending.popleft()
            self.active[request_id] = remaining
        completed = []
        for request_id in list(self.active):
            self.active[request_id] -= 1
            if self.active[request_id] == 0:
                del self.active[request_id]
                completed.append(request_id)
        return completed


def sliding_window_attention(
    query: Sequence[float],
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    window: int,
) -> list[float]:
    """Compute single-query attention over the most recent key/value window."""
    if window < 1 or not keys or len(keys) != len(values):
        raise ValueError("provide matching non-empty keys/values and positive window")
    width = len(query)
    if any(len(row) != width for row in (*keys, *values)):
        raise ValueError("all vectors must have equal width")
    start = max(0, len(keys) - window)
    selected_keys = keys[start:]
    selected_values = values[start:]
    scores = [sum(float(q) * float(k) for q, k in zip(query, key)) / width**0.5 for key in selected_keys]
    peak = max(scores)
    weights = [exp(score - peak) for score in scores]
    denominator = sum(weights)
    return [
        sum(weight * float(row[column]) for weight, row in zip(weights, selected_values)) / denominator
        for column in range(width)
    ]


def trim_messages(messages: Sequence[dict[str, str]], max_chars: int) -> dict[str, object]:
    """Keep system messages and the newest messages that fit a character budget."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    systems = [message for message in messages if message.get("role") == "system"]
    others = [message for message in messages if message.get("role") != "system"]
    chosen = list(systems)
    used = sum(len(message.get("content", "")) for message in systems)
    if used > max_chars:
        raise ValueError("system messages exceed the context budget")
    kept = []
    for message in reversed(others):
        size = len(message.get("content", ""))
        if used + size > max_chars:
            break
        kept.append(message)
        used += size
    kept.reverse()
    chosen.extend(kept)
    return {"messages": chosen, "dropped": len(others) - len(kept), "characters": used}


def run_parallel_tools(
    tools: Sequence[tuple[str, Callable[[], object]]],
    max_workers: int | None = None,
) -> list[dict[str, object]]:
    """Run independent callables concurrently and preserve input-order results."""
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(tool) for _, tool in tools]
        results = []
        for (name, _), future in zip(tools, futures):
            try:
                results.append({"name": name, "ok": True, "result": future.result()})
            except Exception as error:
                results.append({"name": name, "ok": False, "error": f"{type(error).__name__}: {error}"})
        return results
