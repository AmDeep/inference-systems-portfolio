"""Load generator for streaming OpenAI-compatible inference endpoints."""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def _percentile(values: Sequence[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int((len(ordered) - 1) * quantile + 0.5)))
    return ordered[index]


def _one_request(
    endpoint: str,
    model: str,
    prompt: str,
    max_output_tokens: int,
    timeout_s: float,
    headers: Mapping[str, str],
) -> dict[str, object]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_output_tokens,
        "stream": True,
    }
    request_headers = {"Content-Type": "application/json", **headers}
    request = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=request_headers,
        method="POST",
    )
    started = time.perf_counter()
    first_token_ms = None
    output_characters = 0
    completion_tokens = None
    try:
        with urlopen(request, timeout=timeout_s) as response:
            for raw_line in response:
                if not raw_line.startswith(b"data:"):
                    continue
                data = raw_line[5:].strip()
                if not data or data == b"[DONE]":
                    continue
                event = json.loads(data)
                choices = event.get("choices") or []
                if choices:
                    content = (choices[0].get("delta") or {}).get("content")
                    if content:
                        if first_token_ms is None:
                            first_token_ms = (time.perf_counter() - started) * 1000
                        output_characters += len(content)
                usage = event.get("usage")
                if usage and isinstance(usage.get("completion_tokens"), int):
                    completion_tokens = usage["completion_tokens"]
        return {
            "ok": True,
            "ttft_ms": first_token_ms,
            "total_ms": (time.perf_counter() - started) * 1000,
            "output_characters": output_characters,
            "completion_tokens": completion_tokens,
        }
    except HTTPError as error:
        return {"ok": False, "status": error.code}
    except (URLError, TimeoutError, OSError, ValueError) as error:
        return {"ok": False, "error": type(error).__name__}


def benchmark_openai_endpoint(
    endpoint: str,
    model: str,
    prompts: Sequence[str],
    max_output_tokens: int = 128,
    concurrency: int = 4,
    timeout_s: float = 60,
    headers: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Measure TTFT, completion latency, and request throughput for a stream API."""
    if not endpoint.startswith(("http://", "https://")) or not model:
        raise ValueError("endpoint must be an HTTP URL and model must be non-empty")
    if not prompts or any(not prompt for prompt in prompts):
        raise ValueError("prompts must be a non-empty sequence of non-empty strings")
    if max_output_tokens < 1 or concurrency < 1 or timeout_s <= 0:
        raise ValueError("token limit, concurrency, and timeout must be positive")

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        results = list(
            executor.map(
                lambda prompt: _one_request(
                    endpoint, model, prompt, max_output_tokens, timeout_s, headers or {}
                ),
                prompts,
            )
        )
    elapsed_s = time.perf_counter() - started
    successful = [result for result in results if result["ok"]]
    ttft = [result["ttft_ms"] for result in successful if result["ttft_ms"] is not None]
    total = [result["total_ms"] for result in successful]
    token_counts = [result["completion_tokens"] for result in successful]
    return {
        "requests": len(results),
        "successes": len(successful),
        "errors": len(results) - len(successful),
        "wall_time_s": elapsed_s,
        "requests_per_s": len(successful) / elapsed_s if elapsed_s else 0.0,
        "ttft_ms": {"median": statistics.median(ttft) if ttft else None, "p95": _percentile(ttft, 0.95)},
        "total_ms": {"median": statistics.median(total) if total else None, "p95": _percentile(total, 0.95)},
        "output_characters": sum(int(result["output_characters"]) for result in successful),
        "completion_tokens": sum(int(count) for count in token_counts if isinstance(count, int))
        if token_counts and all(isinstance(count, int) for count in token_counts)
        else None,
        "results": results,
    }
