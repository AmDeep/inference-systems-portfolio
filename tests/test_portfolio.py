import json
import random
import tempfile
import unittest
from unittest.mock import patch

from inference_portfolio.autoscaling import QueueAutoscaler
from inference_portfolio.constrained_json import FiniteJSONGrammar
from inference_portfolio.disaggregation import Request, simulate_disaggregated
from inference_portfolio.int4 import dequantize_int4, quantize_int4, reconstruction_metrics
from inference_portfolio.kernels import rmsnorm
from inference_portfolio.kv_cache import PromptPrefixCache, TieredBlockStore
from inference_portfolio.moe import route_top_k
from inference_portfolio.routing import ComplexityRouter, ModelTier, RequestFeatures, TenantSemanticCache
from inference_portfolio.serving import ContinuousBatcher, run_parallel_tools, sliding_window_attention, trim_messages
from inference_portfolio.speculative import verify_proposals
from inference_portfolio import http_benchmark


class PortfolioTests(unittest.TestCase):
    def test_rmsnorm_reference(self):
        output = rmsnorm([[3.0, 4.0]], [1.0, 1.0])
        self.assertAlmostEqual(sum(value * value for value in output[0]) / 2, 1.0, places=5)

    def test_rmsnorm_rejects_wrong_width(self):
        with self.assertRaises(ValueError):
            rmsnorm([[1.0, 2.0]], [1.0])

    def test_disaggregated_schedule_preserves_stage_order(self):
        result = simulate_disaggregated(
            [Request("a", 0, 100, 20), Request("b", 0, 100, 20)], 1, 1, 100, 20
        )
        self.assertEqual([item.request_id for item in result], ["a", "b"])
        self.assertLessEqual(result[0].prefill_end_s, result[0].decode_start_s)
        self.assertLessEqual(result[0].completion_s, result[1].completion_s)

    def test_disaggregated_decode_pool_accepts_early_prefill_completion(self):
        result = simulate_disaggregated(
            [Request("slow", 0, 10, 1), Request("fast", 0, 1, 1)], 2, 1, 1, 1
        )
        by_id = {item.request_id: item for item in result}
        self.assertEqual(by_id["fast"].decode_start_s, 1)
        self.assertEqual(by_id["slow"].decode_start_s, 10)

    def test_tiered_store_spills_and_promotes(self):
        with tempfile.TemporaryDirectory() as directory:
            store = TieredBlockStore(fast_blocks=1, host_bytes=2, disk_dir=directory)
            store.put("a", b"aa")
            store.put("b", b"bb")
            store.put("c", b"cc")
            self.assertEqual(store.tier_of("a"), "disk")
            self.assertEqual(store.get("a"), b"aa")
            self.assertEqual(store.tier_of("a"), "fast")

    def test_prompt_prefix_cache_is_tenant_and_model_scoped(self):
        cache = PromptPrefixCache(max_entries=1)
        key = cache.key("tenant-a", "small", "system", {"tools": []})
        cache.put(key, b"cached-prefix")
        self.assertEqual(cache.get(key), b"cached-prefix")
        self.assertNotEqual(key, cache.key("tenant-b", "small", "system", {"tools": []}))

    def test_finite_json_grammar_filters_and_completes(self):
        grammar = FiniteJSONGrammar({"route": ["small", "large"], "cache": [True, False]})
        allowed = grammar.allowed_tokens('{"route":"', ["small", "large", "invalid"])
        self.assertEqual(allowed, ["small", "large"])
        text = grammar.decode(list('{"route":"small","cache":true}'))
        self.assertTrue(grammar.is_complete(text))
        self.assertEqual(json.loads(text)["route"], "small")

    def test_moe_top_k_and_capacity(self):
        plan = route_top_k([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9]], top_k=1, capacity_factor=0.5)
        self.assertEqual(plan.assignments, ((0,), (0,), (1,)))
        self.assertEqual(plan.loads, (2, 1))
        self.assertEqual(plan.overflow, ((1, 0),))

    def test_int4_round_trip_and_error(self):
        matrix = [[-1.0, -0.5, 0.0, 0.5, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0]]
        packed = quantize_int4(matrix)
        restored = dequantize_int4(packed)
        metrics = reconstruction_metrics(matrix, restored)
        self.assertLessEqual(metrics["max_abs_error"], 1 / 7 + 1e-9)
        self.assertEqual(len(packed.packed), 6)

    def test_speculative_identical_distributions_accept_all(self):
        p = [0.7, 0.3]
        result = verify_proposals([0, 1], [p, p], [p, p], seed=5)
        self.assertEqual(result["tokens"], [0, 1])
        self.assertEqual(result["accepted_proposals"], 2)

    def test_autoscaler_cooldown_and_drain(self):
        scaler = QueueAutoscaler(target_queued_tokens=100, scale_up_cooldown_s=5, scale_down_cooldown_s=10)
        self.assertEqual(scaler.observe(0, 450, 1).desired, 5)
        self.assertEqual(scaler.observe(1, 0, 5).action, "drain")
        self.assertEqual(scaler.observe(5, 0, 5).action, "hold")
        decision = scaler.observe(11, 0, 5)
        self.assertEqual((decision.action, decision.drain), ("drain", 5))

    def test_complexity_router_respects_cost_budget(self):
        router = ComplexityRouter(ModelTier("small", 0.1), ModelTier("large", 1.0))
        result = router.route(RequestFeatures(1000, 1000, complexity=0.9), budget=0.5)
        self.assertEqual(result["model"], "small")

    def test_tenant_cache_isolation(self):
        cache = TenantSemanticCache(threshold=0.5)
        cache.put("tenant-a", "weather in toronto", "A's answer")
        self.assertEqual(cache.get("tenant-a", "weather toronto"), "A's answer")
        self.assertIsNone(cache.get("tenant-b", "weather toronto"))

    def test_continuous_batcher_admits_as_slots_open(self):
        batcher = ContinuousBatcher(max_active=1)
        batcher.submit("long", 2)
        batcher.submit("short", 1)
        self.assertEqual(batcher.step(), [])
        self.assertEqual(batcher.step(), ["long"])
        self.assertEqual(batcher.step(), ["short"])

    def test_sliding_window_ignores_old_values(self):
        output = sliding_window_attention([1.0], [[1.0], [1.0]], [[0.0], [10.0]], window=1)
        self.assertEqual(output, [10.0])

    def test_trim_messages_keeps_system_and_newest(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "new"},
        ]
        result = trim_messages(messages, max_chars=6)
        self.assertEqual(result["messages"], [messages[0], messages[2]])
        self.assertEqual(result["dropped"], 1)

    def test_trim_messages_rejects_budget_smaller_than_system(self):
        with self.assertRaises(ValueError):
            trim_messages([{"role": "system", "content": "long"}], max_chars=2)

    def test_parallel_tools_preserve_input_order_and_report_errors(self):
        def fail():
            raise RuntimeError("offline")

        result = run_parallel_tools([("ok", lambda: 7), ("bad", fail)], max_workers=2)
        self.assertEqual(result[0]["result"], 7)
        self.assertFalse(result[1]["ok"])

    def test_http_benchmark_measures_streaming_results(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def __iter__(self):
                return iter([
                    b'data: {"choices":[{"delta":{"content":"ok"}}]}\n',
                    b"data: [DONE]\n",
                ])

        with patch.object(http_benchmark, "urlopen", return_value=FakeResponse()):
            result = http_benchmark.benchmark_openai_endpoint(
                "http://localhost/v1/chat/completions", "local", ["hello"], concurrency=1
            )
        self.assertEqual((result["requests"], result["successes"], result["errors"]), (1, 1, 0))
        self.assertEqual(result["output_characters"], 2)
        self.assertIsNotNone(result["ttft_ms"]["median"])


if __name__ == "__main__":
    unittest.main()
