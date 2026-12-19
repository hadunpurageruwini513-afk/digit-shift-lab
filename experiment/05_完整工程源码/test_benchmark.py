"""Hardware smoke checks, using toy models only."""
import json
import unittest

import torch
from torch import nn

from benchmark import benchmark


class BenchmarkTests(unittest.TestCase):
    def check_run(self, d):
        net = nn.Sequential(nn.BatchNorm2d(1), nn.Dropout(), nn.Flatten(),
                            nn.Linear(64, 10)).to(d)
        net[1].eval()
        net[-1].bias.requires_grad_(False)
        flags = [m.training for m in net.modules()]
        state = {k:v.clone() for k,v in net.state_dict().items()}
        rng = torch.get_rng_state()
        calls = []
        def trace(m, args):
            calls.append((len(args[0]), m.training, torch.is_inference_mode_enabled()))
        net.register_forward_pre_hook(trace)
        def settings():
            return (torch.get_num_threads(), torch.get_float32_matmul_precision(),
                    torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32)
        previous = settings()
        result = benchmark(net, d)
        self.assertEqual(settings(), previous)
        self.assertEqual(result["cpu_threads"], 1)
        self.assertEqual(result["matmul_precision"], "highest")
        json.dumps(result, allow_nan=False)
        self.assertEqual(flags, [m.training for m in net.modules()])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(len(calls), 240)
        for n in (1,128):
            self.assertEqual(calls.count((n, False, True)), 120)
        for k,v in net.state_dict().items():
            self.assertTrue(torch.equal(state[k], v))
        self.assertEqual(result["params"], 652)
        self.assertEqual(result["trainable_params"], 642)
        for k in ("latency_ms", "throughput_ips"):
            self.assertGreater(result[k], 0)
        self.assertGreaterEqual(result["latency_p95_ms"], result["latency_ms"])
        self.assertAlmostEqual(result["throughput_ips"]*result["throughput_seconds"],12800)
        if d == "cuda":
            self.assertFalse(result["cuda_matmul_allow_tf32"])
            self.assertFalse(result["cudnn_allow_tf32"])
            self.assertFalse(result["cudnn_benchmark"])
            self.assertGreaterEqual(result["cuda_peak_reserved_bytes"], result["peak_memory_bytes"])
            self.assertEqual(result["peak_memory_bytes"]-result["cuda_baseline_bytes"],
                             result["cuda_delta_bytes"])
            self.assertGreaterEqual(result["cuda_delta_bytes"], 128*64*4)
        else:
            self.assertIsNone(result["cuda_peak_allocated_bytes"])
            self.assertIsNone(result["peak_memory_bytes"])
            self.assertGreater(result["cpu_process_peak_bytes"], 0)

    def test_cpu(self):
        self.check_run("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "No CUDA device")
    def test_cuda(self):
        self.check_run("cuda")

    def test_failure_paths(self):
        bad = nn.Sequential(nn.Flatten(), nn.Linear(64, 11))
        with self.assertRaises(ValueError):
            benchmark(bad, "cpu")
        self.assertTrue(bad.training and bad[0].training)
        with self.assertRaises(ValueError):
            benchmark(bad.double(), "cpu")
        with self.assertRaises(ValueError):
            benchmark(bad, "meta")
        nan_model = nn.Sequential(nn.Flatten(), nn.Linear(64,10))
        with torch.no_grad():
            nan_model[-1].bias.fill_(float("nan"))
        with self.assertRaises(ValueError):
            benchmark(nan_model, "cpu")


if __name__ == "__main__":
    unittest.main()
