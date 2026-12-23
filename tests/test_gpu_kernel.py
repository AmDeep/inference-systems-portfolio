import unittest

from inference_portfolio import triton_rmsnorm


@unittest.skipIf(
    triton_rmsnorm.torch is None
    or triton_rmsnorm.triton is None
    or not triton_rmsnorm.torch.cuda.is_available(),
    "requires CUDA, PyTorch, and Triton",
)
class TritonKernelTests(unittest.TestCase):
    def test_rmsnorm_accuracy_matrix(self):
        torch = triton_rmsnorm.torch
        cases = [
            (1, 1, torch.float32),
            (2, 63, torch.float32),
            (7, 128, torch.float16),
            (13, 257, torch.float32),
            (32, 1024, torch.float16),
        ]
        torch.manual_seed(123)
        for rows, width, dtype in cases:
            with self.subTest(rows=rows, width=width, dtype=dtype):
                x = torch.randn((rows, width), device="cuda", dtype=dtype)
                weight = torch.randn((width,), device="cuda", dtype=dtype)
                expected = triton_rmsnorm.torch_reference(x, weight)
                actual = triton_rmsnorm.rmsnorm_cuda(x, weight)
                tolerance = 2e-2 if dtype == torch.float16 else 1e-4
                torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)

    def test_rmsnorm_supports_both_launch_configurations(self):
        torch = triton_rmsnorm.torch
        x = torch.randn((8, 257), device="cuda", dtype=torch.float32)
        weight = torch.randn((257,), device="cuda", dtype=torch.float32)
        expected = triton_rmsnorm.torch_reference(x, weight)
        for warps in (4, 8):
            with self.subTest(num_warps=warps):
                actual = triton_rmsnorm.rmsnorm_cuda(x, weight, num_warps=warps)
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    def test_rmsnorm_rejects_invalid_layout_and_launch_configuration(self):
        torch = triton_rmsnorm.torch
        noncontiguous = torch.randn((4, 8), device="cuda").t()
        weight = torch.ones((4,), device="cuda")
        with self.assertRaises(ValueError):
            triton_rmsnorm.rmsnorm_cuda(noncontiguous, weight)
        contiguous = torch.randn((4, 4), device="cuda")
        with self.assertRaises(ValueError):
            triton_rmsnorm.rmsnorm_cuda(contiguous, weight, num_warps=2)
        with self.assertRaises(ValueError):
            triton_rmsnorm.rmsnorm_cuda(contiguous, weight, eps=0)


if __name__ == "__main__":
    unittest.main()
