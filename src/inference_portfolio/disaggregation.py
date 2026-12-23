"""Discrete-event simulator for separate prefill and decode worker pools."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence


@dataclass(frozen=True)
class Request:
    request_id: str
    arrival_s: float
    prefill_tokens: int
    decode_tokens: int


@dataclass(frozen=True)
class Completion:
    request_id: str
    prefill_start_s: float
    prefill_end_s: float
    decode_start_s: float
    completion_s: float


def simulate_disaggregated(
    requests: Sequence[Request],
    prefill_workers: int,
    decode_workers: int,
    prefill_tokens_per_s: float,
    decode_tokens_per_s: float,
) -> list[Completion]:
    """Schedule requests through independent FIFO prefill and decode pools."""
    if prefill_workers < 1 or decode_workers < 1:
        raise ValueError("worker counts must be positive")
    if prefill_tokens_per_s <= 0 or decode_tokens_per_s <= 0:
        raise ValueError("service rates must be positive")
    if any(r.arrival_s < 0 or r.prefill_tokens < 1 or r.decode_tokens < 1 for r in requests):
        raise ValueError("requests require non-negative arrival and positive token counts")

    prefill_free = [0.0] * prefill_workers
    decode_free = [0.0] * decode_workers
    prefill_jobs: list[tuple[Request, float, float]] = []
    for request in sorted(requests, key=lambda item: (item.arrival_s, item.request_id)):
        p_worker = min(range(prefill_workers), key=prefill_free.__getitem__)
        p_start = max(request.arrival_s, prefill_free[p_worker])
        p_end = p_start + request.prefill_tokens / prefill_tokens_per_s
        prefill_free[p_worker] = p_end
        prefill_jobs.append((request, p_start, p_end))

    results: list[Completion] = []
    for request, p_start, p_end in sorted(prefill_jobs, key=lambda job: (job[2], job[0].request_id)):
        d_worker = min(range(decode_workers), key=decode_free.__getitem__)
        d_start = max(p_end, decode_free[d_worker])
        done = d_start + request.decode_tokens / decode_tokens_per_s
        decode_free[d_worker] = done
        results.append(Completion(request.request_id, p_start, p_end, d_start, done))
    return sorted(results, key=lambda item: (item.prefill_start_s, item.request_id))
