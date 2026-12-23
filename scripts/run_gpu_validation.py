"""Run correctness and timing checks on an attached CUDA GPU."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from inference_portfolio import triton_rmsnorm


def _write(path: Path, result: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def _unavailable_reason() -> str | None:
    if triton_rmsnorm.torch is None:
        return "PyTorch is not installed"
    if triton_rmsnorm.triton is None:
        return "Triton is not installed"
    if not triton_rmsnorm.torch.cuda.is_available():
        return "PyTorch cannot access a CUDA device"
    return None


def _run_matrix() -> list[dict[str, object]]:
    torch = triton_rmsnorm.torch
    cases = [
        (1, 1, torch.float32),
        (2, 63, torch.float32),
        (7, 128, torch.float16),
        (13, 257, torch.float32),
        (32, 1024, torch.float16),
    ]
    rows = []
    torch.manual_seed(2026)
    for row_count, width, dtype in cases:
        x = torch.randn((row_count, width), device="cuda", dtype=dtype)
        weight = torch.randn((width,), device="cuda", dtype=dtype)
        expected = triton_rmsnorm.torch_reference(x, weight)
        tolerance = 2e-2 if dtype == torch.float16 else 1e-4
        for warps in (4, 8):
            actual = triton_rmsnorm.rmsnorm_cuda(x, weight, num_warps=warps)
            torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
            error = (actual.float() - expected.float()).abs()
            rows.append({
                "shape": [row_count, width],
                "dtype": str(dtype),
                "num_warps": warps,
                "status": "passed",
                "max_abs_error": error.max().item(),
                "tolerance": tolerance,
            })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/gpu_validation.json")
    args = parser.parse_args()
    output = Path(args.output)
    reason = _unavailable_reason()
    environment = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": getattr(triton_rmsnorm.torch, "__version__", None),
        "triton": getattr(triton_rmsnorm.triton, "__version__", None),
        "cuda_runtime": getattr(getattr(triton_rmsnorm.torch, "version", None), "cuda", None),
    }
    result: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment,
    }
    if reason:
        result.update({"status": "not_run", "issue": reason})
        _write(output, result)
        print(json.dumps(result, indent=2))
        return 2

    torch = triton_rmsnorm.torch
    properties = torch.cuda.get_device_properties(0)
    result["hardware"] = {
        "name": properties.name,
        "compute_capability": f"{properties.major}.{properties.minor}",
        "total_memory_bytes": properties.total_memory,
    }
    try:
        result["correctness_matrix"] = _run_matrix()
        result["benchmark"] = triton_rmsnorm.benchmark_rmsnorm()
        result["status"] = "passed"
        exit_code = 0
    except Exception as error:
        result["status"] = "failed"
        result["issue"] = {"type": type(error).__name__, "message": str(error)}
        exit_code = 1
    _write(output, result)
    print(json.dumps(result, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
