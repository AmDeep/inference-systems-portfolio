"""Optional fused Triton RMSNorm kernel and benchmark entry point."""

from __future__ import annotations

try:
    import torch
    import triton
    import triton.language as tl
    import triton.testing as triton_testing
except ImportError:
    torch = None
    triton = None
    tl = None
    triton_testing = None


if triton is not None:

    @triton.jit
    def _rmsnorm_kernel(X, W, Y, N: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        values = tl.load(X + row * N + cols, cols < N, other=0)
        gains = tl.load(W + cols, cols < N, other=1)
        mean_square = tl.sum(values * values, axis=0) / N
        normalized = values * tl.rsqrt(mean_square + EPS) * gains
        tl.store(Y + row * N + cols, normalized, cols < N)


def rmsnorm_cuda(x, weight, eps: float = 1e-6):
    """Run the fused kernel on contiguous CUDA tensors."""
    if torch is None or triton is None:
        raise RuntimeError("Install the optional GPU dependencies to run this kernel")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required to run this kernel")
    if x.ndim != 2 or weight.ndim != 1 or x.shape[1] != weight.shape[0]:
        raise ValueError("expected x=[rows, width] and weight=[width]")
    if not x.is_cuda or not weight.is_cuda or not x.is_contiguous():
        raise ValueError("inputs must be contiguous CUDA tensors")
    rows, width = x.shape
    output = torch.empty_like(x)
    _rmsnorm_kernel[(rows,)](
        x, weight, output, width, eps, triton.next_power_of_2(width)
    )
    return output


def main() -> None:
    if torch is None or triton is None or not torch.cuda.is_available():
        raise SystemExit("GPU benchmark unavailable: install CUDA, PyTorch, Triton, and a CUDA GPU")
    torch.manual_seed(7)
    x = torch.randn((2048, 4096), device="cuda", dtype=torch.float16)
    weight = torch.ones((4096,), device="cuda", dtype=torch.float16)
    reference = x * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + 1e-6).to(x.dtype)
    actual = rmsnorm_cuda(x, weight)
    torch.testing.assert_close(actual, reference, rtol=2e-2, atol=2e-2)
    ms = triton_testing.do_bench(lambda: rmsnorm_cuda(x, weight))
    print(f"shape={tuple(x.shape)} dtype={x.dtype} triton_ms={ms:.4f} correctness=passed")


if __name__ == "__main__":
    main()
