# Testing, Results, and Open Issues

## Current outcomes

The CPU-only reference suite runs with Python 3.10+:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python scripts/run_benchmarks.py
```

Latest local run: **19 tests passed; 3 CUDA tests skipped**. The committed CPU run is in [`results/cpu_reference.json`](../results/cpu_reference.json), timestamped `2026-12-23T01:39:28Z`. On Python 3.13.18 and 4 reported CPUs, its 25-sample medians were: RMSNorm reference 2.02 ms, INT4 quantization 3.50 ms, top-2 MoE routing 1.09 ms, and disaggregation scheduling 0.79 ms. These measurements describe the Python reference implementations only.

The CUDA correctness and performance runner is:

```bash
PYTHONPATH=src python scripts/run_gpu_validation.py
```

It writes [`results/gpu_validation.json`](../results/gpu_validation.json). A successful report includes device name and compute capability, a dtype/shape/launch-configuration correctness matrix, maximum absolute error, native PyTorch latency, tuned Triton latency, estimated effective bandwidth, and speedup. `status: not_run` is an environment limitation, not a passing GPU test. `status: failed` includes the captured failure.

Latest local GPU outcome: **not run**. The report records `PyTorch is not installed`; `nvidia-smi` is also unavailable in this workspace. The command returns exit code 2 for this condition so automation cannot mistake the missing device for a successful benchmark.

## Known issues and evidence gaps

| Area | Current status | Evidence needed |
| --- | --- | --- |
| RMSNorm Triton kernel | GPU run not available in the authoring workspace | Run on CUDA hardware; retain the generated report and check numerical tolerance |
| Nsight Compute | Not run | Capture memory throughput and occupancy on a named GPU |
| Prefill/decode separation | Deterministic simulator only | Run separate model-serving pools over a real interconnect and measure TTFT/throughput |
| KV block tiers | Process-memory and local-disk prototype | Integrate a device allocator and measure decode stalls under eviction |
| MoE routing | Routing/capacity logic only | Measure all-to-all cost and expert imbalance on multiple GPUs |
| INT4 | Quantization reconstruction metrics only | Evaluate model-level perplexity or task quality on a named calibration set |
| Speculative decoding | Probability-distribution harness only | Run draft and target models and compare acceptance rate, throughput, and output distribution |
| Autoscaling | Queue policy simulator only | Exercise a Kubernetes/KEDA deployment with startup, drain, and cost measurements |
| Endpoint benchmark | Implemented, not run against serving engines | Run identical prompts and settings against each engine on the same hardware |

Do not compare results from different GPUs, model versions, quantization settings, prompt sets, or concurrency levels as if they were controlled experiments. Keep those settings with each report.

## Running on a GPU runner

The optional `GPU Validation` workflow is manual and uses a self-hosted GitHub Actions runner labeled `self-hosted`, `linux`, `x64`, `gpu`, and `cuda`. Provision that runner with a compatible Python, CUDA, PyTorch, and Triton stack before selecting `run_gpu=true`. The workflow uploads `gpu-validation-results` as an artifact. The same script can be run locally on a CUDA-enabled workstation.

This workspace currently has no visible NVIDIA device, PyTorch, or Triton installation. The GPU status file therefore records an unrun result rather than inventing performance numbers.
