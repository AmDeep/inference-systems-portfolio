"""Small reproducible CPU benchmarks for the included reference workloads."""

from __future__ import annotations

import json
import os
import platform
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from inference_portfolio.disaggregation import Request, simulate_disaggregated
from inference_portfolio.int4 import quantize_int4
from inference_portfolio.kernels import rmsnorm
from inference_portfolio.moe import route_top_k


def _measure(operation, rounds: int = 25) -> dict[str, float | int]:
    samples = []
    for _ in range(rounds):
        started = time.perf_counter()
        operation()
        samples.append((time.perf_counter() - started) * 1000)
    ordered = sorted(samples)
    return {
        "rounds": rounds,
        "median_ms": statistics.median(samples),
        "p95_ms": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
    }


def run_cpu_benchmarks() -> dict[str, object]:
    rng = random.Random(2026)
    matrix = [[rng.uniform(-1, 1) for _ in range(128)] for _ in range(128)]
    weights = [1.0] * 128
    gates = [[rng.random() for _ in range(16)] for _ in range(512)]
    requests = [Request(str(i), i * 0.001, 512 + i % 128, 64 + i % 32) for i in range(512)]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "device": "CPU",
        },
        "gpu_kernel": {"status": "not_run", "reason": "No CUDA GPU, PyTorch, or Triton in this environment"},
        "workloads": {
            "rmsnorm_reference_128x128": _measure(lambda: rmsnorm(matrix, weights)),
            "int4_quantize_128x128": _measure(lambda: quantize_int4(matrix)),
            "moe_route_512x16_top2": _measure(lambda: route_top_k(gates, top_k=2)),
            "disaggregation_schedule_512_requests": _measure(
                lambda: simulate_disaggregated(requests, 4, 8, 20000, 5000)
            ),
        },
    }


def write_results(path: str | Path = "results/cpu_reference.json") -> dict[str, object]:
    result = run_cpu_benchmarks()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
