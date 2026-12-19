"""Live CUDA tests for EXL3 quantizer parity, cuBLAS TF32/FP32 Hessian/QEP, and 32GB VRAM async streaming."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from tools.exl3_quant.bridge import Exl3MetalQuantizer, find_library
from tools.exl3_quant.calibrate import HessianAccumulator
from tools.exl3_quant.cuda_stream import (
    CudaHessianAccumulator,
    CudaQepAccumulator,
    PinnedLayerStreamer,
    VramPolicy,
    select_vram_policy,
)
from tools.exl3_quant.quant_helpers import QepAccumulator, compute_qep_target_weight


class TestCudaExl3Quant(unittest.TestCase):
    """End-to-end CUDA EXL3 quantizer and 32GB VRAM streaming verification on NVIDIA GPUs."""

    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA device unavailable")
        try:
            cls.lib_path = find_library()
        except FileNotFoundError as exc:
            raise unittest.SkipTest(str(exc))

    def test_vram_policy_streams_70gb_on_32gb_and_keeps_small_resident(self) -> None:
        p_large = select_vram_policy(model_bytes=70 * 1024**3, device="cuda:0")
        if p_large.total_bytes < 80 * 1024**3:
            self.assertFalse(p_large.resident)
            self.assertEqual(p_large.prefetch_layers, 1)
        p_small = select_vram_policy(model_bytes=256 * 1024**2, device="cuda:0")
        self.assertTrue(p_small.resident)
        self.assertEqual(p_small.prefetch_layers, 0)

    def test_pinned_layer_streamer_async_matches_resident_bit_exact(self) -> None:
        torch.manual_seed(7)
        layers_res = [torch.nn.Linear(256, 256, bias=False, dtype=torch.bfloat16) for _ in range(4)]
        layers_str = [torch.nn.Linear(256, 256, bias=False, dtype=torch.bfloat16) for _ in range(4)]
        for a, b in zip(layers_res, layers_str):
            b.weight.data.copy_(a.weight.data)

        x = torch.randn(4, 32, 256, dtype=torch.bfloat16)
        with torch.no_grad():
            y_res = x.to("cuda:0")
            for layer in layers_res:
                layer.to("cuda:0")
                y_res = layer(y_res)
            y_res_cpu = y_res.cpu()

            policy = VramPolicy("cuda:0", 32 * 1024**3, 32 * 1024**3, 70 * 1024**3, resident=False, prefetch_layers=1)
            streamer = PinnedLayerStreamer(layers_str, policy)
            streamer.prefetch(0)
            y_str = x.pin_memory().to("cuda:0", non_blocking=True)
            for idx in range(len(layers_str)):
                layer = streamer.acquire(idx)
                y_str = layer(y_str)
                streamer.release(idx)
            y_str_cpu = y_str.cpu()

        self.assertTrue(torch.equal(y_res_cpu, y_str_cpu))
        for layer in layers_str:
            self.assertFalse(layer.weight.is_cuda)

    def test_cuda_hessian_and_qep_accumulators_match_cpu_fp64(self) -> None:
        rng = np.random.default_rng(123)
        k = 256
        x_q = rng.standard_normal((128, k)).astype(np.float32) * 0.5
        x_bf = x_q + rng.standard_normal((128, k)).astype(np.float32) * 0.05

        cpu_h = HessianAccumulator(k)
        cpu_h.update(x_q)
        h_cpu = cpu_h.finalize()

        gpu_h = CudaHessianAccumulator(k, device="cuda:0", use_tf32=False)
        gpu_h.update(torch.from_numpy(x_q).cuda())
        h_gpu = gpu_h.finalize()
        self.assertLess(float(np.max(np.abs(h_cpu - h_gpu))), 1e-5)

        # Verify C-ABI cuBLAS X^T X entry point matches CPU FP64 too.
        with Exl3MetalQuantizer(lib_path=self.lib_path) as q:
            h_cabi = q.hessian_outer_f32(x_q, alpha=1.0 / x_q.shape[0], beta=0.0, use_tf32=False)
        self.assertLess(float(np.max(np.abs(h_cpu - h_cabi))), 1e-5)

        # Verify CUDA QEP accumulator matches CPU QEP accumulator.
        cpu_qep = QepAccumulator(k)
        cpu_qep.update(x_q, x_bf)
        hq_c, dc_c, mx_c = cpu_qep.finalize()

        gpu_qep = CudaQepAccumulator(k, device="cuda:0", use_tf32=False)
        gpu_qep.update(torch.from_numpy(x_q).cuda(), torch.from_numpy(x_bf).cuda())
        hq_g, dc_g, mx_g = gpu_qep.finalize()
        self.assertLess(float(np.max(np.abs(hq_c - hq_g))), 1e-5)
        self.assertLess(float(np.max(np.abs(dc_c - dc_g))), 1e-5)
        self.assertLess(float(np.max(np.abs(mx_c - mx_g))), 1e-5)

        w = rng.standard_normal((128, k)).astype(np.float32) * 0.04
        wt_c = compute_qep_target_weight(w, dc_c, hq_c, qep_alpha=0.5)
        wt_g = compute_qep_target_weight(w, dc_g, hq_g, qep_alpha=0.5)
        self.assertLess(float(np.max(np.abs(wt_c - wt_g))), 1e-4)

    def test_cuda_exl3_dequant_parity_and_monotonic_snr(self) -> None:
        rng = np.random.default_rng(999)
        w = (rng.standard_normal((256, 256)) * 0.04).astype(np.float32)
        prev_snr = -100.0
        with Exl3MetalQuantizer(lib_path=self.lib_path, workspace_mib=256) as q:
            for bits, fast in ((2.0, True), (3.0, True), (4.0, True), (5.0, True), (6.0, False)):
                qt = q.quantize_layer(w, bits=bits, codebook="mul1", fast_sram=fast, return_weight_q=True, seed=17)
                w_deq = qt.dequantize(transpose_nk=True, lib_path=self.lib_path)
                diff = float(np.max(np.abs(qt.weight_q - w_deq)))
                self.assertLess(diff, 1e-4, f"bits={bits} fast={fast} max diff={diff}")
                self.assertGreater(qt.stats.snr_db, prev_snr + 2.0)
                prev_snr = qt.stats.snr_db


if __name__ == "__main__":
    unittest.main()
