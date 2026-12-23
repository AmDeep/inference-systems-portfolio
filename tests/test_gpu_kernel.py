import unittest

from inference_portfolio import triton_rmsnorm


@unittest.skipIf(
    triton_rmsnorm.torch is None
    or triton_rmsnorm.triton is None
    or not triton_rmsnorm.torch.cuda.is_available(),
    "requires CUDA, PyTorch, and Triton",
)
class TritonKernelTests(unittest.TestCase):
    def test_rmsnorm_matches_torch_reference(self):
        torch = triton_rmsnorm.torch
        x = torch.randn((4, 128), device="cuda", dtype=torch.float32)
        weight = torch.randn((128,), device="cuda", dtype=torch.float32)
        expected = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6) * weight
        actual = triton_rmsnorm.rmsnorm_cuda(x, weight)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
