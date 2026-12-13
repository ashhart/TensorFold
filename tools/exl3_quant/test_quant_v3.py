"""Unit tests for EXL3 v3 math helpers (QEP/GPTAQ, adaptive EB shrinkage, bias absorption, mixed-BPW)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.exl3_quant.block_finetune import finetune_linear_scales
from tools.exl3_quant.bridge import Exl3MetalQuantizer, dequantize_exl3, find_library
from tools.exl3_quant.budget import (
    LayerSpec, effective_bpw, layer_sensitivity_weight, moe_group_key,
    plan_empirical_mixed_bpw, plan_weighted_mixed_bpw,
)
from tools.exl3_quant.calibrate import HessianAccumulator
from tools.exl3_quant.calibrate_qep import SequentialQepCalibrator, gpu_gram_f64
from tools.exl3_quant.convert import ShardedSafetensorsWriter, convert_model
from tools.exl3_quant.quant_helpers import (
    QepAccumulator,
    absorb_bias_dc,
    adaptive_eb_shrink_hessians,
    compute_qep_target_weight,
    compute_swiglu_scales,
    load_fisher_sensitivities,
)


def _has_quant_lib() -> bool:
    try:
        find_library()
        return True
    except FileNotFoundError:
        return False


class TestQuantV3Helpers(unittest.TestCase):
    @unittest.skipUnless(np is not None, "numpy required")
    def test_qep_cancels_linear_input_drift(self) -> None:
        rng = np.random.default_rng(7)
        t_n, k, n = 512, 32, 24
        x_bf = rng.standard_normal((t_n, k)).astype(np.float32)
        # Systematic quantized-input scaling drift: X_q = 0.9 * X_bf + small noise
        x_q = (0.9 * x_bf + 0.02 * rng.standard_normal((t_n, k))).astype(np.float32)
        w = rng.standard_normal((n, k)).astype(np.float32)
        acc = QepAccumulator(k)
        acc.update(x_q, x_bf)
        h_q, dc, _ = acc.finalize()
        w_tgt = compute_qep_target_weight(w, dc, h_q, qep_alpha=1.0, qep_damp=1e-4)
        err_before = float(np.mean((x_q @ w.T - x_bf @ w.T) ** 2))
        err_after = float(np.mean((x_q @ w_tgt.T - x_bf @ w.T) ** 2))
        self.assertLess(err_after, err_before * 0.15)

    @unittest.skipUnless(np is not None, "numpy required")
    def test_adaptive_eb_shrink_preserves_full_rank_and_rescues_starved(self) -> None:
        rng = np.random.default_rng(13)
        dim = 64
        h_all = np.zeros((4, dim, dim), dtype=np.float64)
        # Experts 0, 1: full-rank well-sampled (high effective rank)
        for e in (0, 1):
            x = rng.standard_normal((1024, dim))
            h_all[e] = (x.T @ x) / 1024.0
        # Expert 2: starved rank-3 expert (tiny effective rank)
        x_low = rng.standard_normal((3, dim))
        h_all[2] = (x_low.T @ x_low) / 3.0
        # Expert 3: zero Hessian
        shrunk, st = adaptive_eb_shrink_hessians(h_all, reff_pivot=24.0, min_lam_mean=0.05, max_lam_mean=0.80)
        self.assertGreater(st["lam_mean_max"], 0.75)
        self.assertLess(st["lam_mean_min"], 0.45)
        # Starved and zero experts must become strictly positive definite
        for e in range(4):
            eigs = np.linalg.eigvalsh(shrunk[e])
            self.assertGreater(float(eigs.min()), 0.0)

    @unittest.skipUnless(np is not None, "numpy required")
    def test_swiglu_balance_and_bias_dc(self) -> None:
        rng = np.random.default_rng(21)
        w_dn = rng.standard_normal((32, 64)).astype(np.float32)
        h_dn = np.diag(np.linspace(0.5, 50.0, 64))
        s = compute_swiglu_scales(w_dn, h_dn)
        self.assertAlmostEqual(float(np.exp(np.mean(np.log(s)))), 1.0, places=5)
        w_hat = w_dn * 0.95
        b = np.zeros((32,), dtype=np.float32)
        mean_x = rng.standard_normal((64,)).astype(np.float32)
        b_new = absorb_bias_dc(b, w_dn, w_hat, mean_x)
        np.testing.assert_allclose(w_hat @ mean_x + b_new, w_dn @ mean_x, atol=1e-4)

    def test_weighted_mixed_bpw_favors_early_late_and_down_proj(self) -> None:
        specs = []
        for li in range(16):
            specs.append(LayerSpec(f"model.layers.{li}.self_attn.o_proj", 1024, 1024, "attn"))
            specs.append(LayerSpec(f"model.layers.{li}.mlp.gate_proj", 1024, 2048, "mlp"))
            specs.append(LayerSpec(f"model.layers.{li}.mlp.down_proj", 2048, 1024, "mlp"))
        plan = plan_weighted_mixed_bpw(specs, target_bpw=3.75, codebook="mul1", min_bpw=3.0, max_bpw=5.0, num_layers=16)
        self.assertLessEqual(effective_bpw(specs, plan), 3.76)
        self.assertGreaterEqual(plan["model.layers.0.self_attn.o_proj"], plan["model.layers.8.mlp.gate_proj"])
        self.assertGreater(layer_sensitivity_weight("model.layers.0.mlp.down_proj", 16), layer_sensitivity_weight("model.layers.8.mlp.gate_proj", 16))

    def test_fisher_mixed_bpw_respects_measured_sensitivities(self) -> None:
        import json, tempfile

        specs = [
            LayerSpec("layers.0.v_proj", 1024, 256, "attn"),
            LayerSpec("layers.8.gate_proj", 1024, 2048, "mlp"),
            LayerSpec("layers.8.up_proj", 1024, 2048, "mlp"),
            LayerSpec("layers.15.down_proj", 2048, 1024, "mlp"),
        ]
        summary = {
            "layers.0.v_proj": {"shape": [256, 1024], "f_layer": 5.0e-5},
            "layers.8.gate_proj": {"shape": [2048, 1024], "f_layer": 1.0e-6},
            "layers.8.up_proj": {"shape": [2048, 1024], "f_layer": 1.0e-6},
            "layers.15.down_proj": {"shape": [1024, 2048], "f_layer": 4.0e-5},
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fisher.json"
            p.write_text(json.dumps(summary))
            sens = load_fisher_sensitivities(p)
        plan = plan_weighted_mixed_bpw(specs, target_bpw=4.0, sensitivities=sens, codebook="mul1", min_bpw=3.0, max_bpw=6.0)
        self.assertLessEqual(effective_bpw(specs, plan), 4.01)
        self.assertGreater(plan["layers.0.v_proj"], plan["layers.8.gate_proj"])
        self.assertGreater(plan["layers.15.down_proj"], plan["layers.8.up_proj"])

    def test_no_quantiser_tool_runs_code_from_the_checkpoint_it_reads(self) -> None:
        """A checkpoint folder is input: its tokenizer loads from local files and never runs the folder's Python."""
        tools = sorted(Path(__file__).resolve().parent.glob("*.py"))
        sources = {p.name: p.read_text(encoding="utf-8") for p in tools if p.name != Path(__file__).name}
        for name, text in sources.items():
            self.assertNotIn("trust_remote_code=True", text, name)
        loads = [(name, line) for name, text in sources.items() for line in text.splitlines() if "AutoTokenizer.from_pretrained(" in line]
        self.assertGreaterEqual(len(loads), 3)
        for name, line in loads:
            self.assertIn("local_files_only=True", line, name)

    def test_homogeneous_moe_and_empirical_mixed_bpw(self) -> None:
        self.assertEqual(
            moe_group_key("model.layers.3.mlp.experts.17.gate_proj.weight"),
            "model.layers.3.mlp.experts.gate_proj",
        )
        self.assertIsNone(moe_group_key("model.layers.3.self_attn.q_proj.weight"))
        specs = [
            LayerSpec("model.layers.0.self_attn.q_proj.weight", 256, 256),
            *[LayerSpec(f"model.layers.0.mlp.experts.{e}.down_proj.weight", 256, 256) for e in range(4)],
            *[LayerSpec(f"model.layers.1.mlp.experts.{e}.down_proj.weight", 256, 256) for e in range(4)],
        ]
        # Give experts in layer 0 slightly different empirical curves; homogeneous_moe must still keep them uniform.
        curves = {}
        for i, sp in enumerate(specs):
            scale = 1.0 + 0.05 * (i % 3) + (0.6 if "layers.0" in sp.name else 0.0)
            curves[sp.name] = {2.0: 0.20 * scale, 3.0: 0.10 * scale, 4.0: 0.05 * scale, 5.0: 0.025 * scale}
        plan = plan_empirical_mixed_bpw(
            specs, measured_curves=curves, target_bpw=3.5, codebook="mul1",
            min_bpw=2.0, max_bpw=5.0, group_homogeneous_moe=True,
        )
        self.assertLessEqual(effective_bpw(specs, plan), 3.51)
        l0_bits = {plan[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] for e in range(4)}
        l1_bits = {plan[f"model.layers.1.mlp.experts.{e}.down_proj.weight"] for e in range(4)}
        self.assertEqual(len(l0_bits), 1)
        self.assertEqual(len(l1_bits), 1)
        self.assertGreaterEqual(next(iter(l0_bits)), next(iter(l1_bits)))

    @unittest.skipUnless(np is not None, "numpy required")
    def test_gpu_gram_and_sequential_qep_calibrator(self) -> None:
        rng = np.random.default_rng(91)
        x = rng.standard_normal((16, 8, 32)).astype(np.float32)
        gram, n = gpu_gram_f64(x, 32)
        self.assertEqual(n, 128)
        x2 = x.reshape(-1, 32).astype(np.float64)
        np.testing.assert_allclose(gram, x2.T @ x2, rtol=1e-5, atol=1e-5)

        acc = HessianAccumulator(32)
        acc.update(x)
        np.testing.assert_allclose(acc.finalize(), (x2.T @ x2) / 128.0, rtol=1e-5, atol=1e-5)

        cal = SequentialQepCalibrator(qep_alpha=0.5)
        hq, dc, mx = cal.collect_projection_stats(32, [x * 0.9], [x])
        self.assertEqual(hq.shape, (32, 32))
        self.assertEqual(dc.shape, (32, 32))
        self.assertEqual(mx.shape, (32,))
        self.assertGreater(float(np.linalg.norm(dc)), 0.0)

    @unittest.skipUnless(np is not None and _has_quant_lib(), "numpy and built libtf_exl3_quant required")
    def test_block_finetune_is_stock_exl3_compatible_and_monotonic(self) -> None:
        rng = np.random.default_rng(123)
        k, n = 128, 128
        w = (rng.standard_normal((n, k)) * 0.05).astype(np.float32)
        x = rng.standard_normal((256, k)).astype(np.float32)
        y_bf = x @ w.T
        h = ((x.T @ x) / float(x.shape[0])).astype(np.float32)
        with Exl3MetalQuantizer(workspace_mib=128) as q:
            qt = q.quantize_layer(w, hessian=h, bits=4.0, codebook="mul1", fast_sram=True, return_weight_q=True, seed=7)
        # Deliberately perturb suh/svh with channel-varying drift so fine-tuning must recover both axes.
        suh_bad = (qt.suh.astype(np.float32) * np.linspace(0.82, 0.92, qt.k)).astype(np.float16)
        svh_bad = (qt.svh.astype(np.float32) * np.linspace(0.84, 0.94, qt.n)).astype(np.float16)
        w_bad = dequantize_exl3(qt.trellis, suh_bad, svh_bad, qt.k, qt.n, bits=4.0, codebook="mul1", transpose_nk=True)
        suh_ft, svh_ft, _, rep = finetune_linear_scales(w_bad, suh_bad, svh_bad, x, y_bf, steps=50, lr=2e-2)
        self.assertTrue(rep.accepted)
        self.assertLess(rep.mse_after, rep.mse_before * 0.25)
        # Verify exact stock-EXL3 dequantization with updated FP16 suh/svh matches fine-tuned output MSE.
        w_ft = dequantize_exl3(qt.trellis, suh_ft, svh_ft, qt.k, qt.n, bits=4.0, codebook="mul1", transpose_nk=True)
        real_mse = float(np.mean((x @ w_ft.T - y_bf) ** 2))
        self.assertAlmostEqual(real_mse, rep.mse_after, delta=1e-5)
        # Monotonic rollback when already exact.
        suh_id, svh_id, _, rep_id = finetune_linear_scales(w, qt.suh, qt.svh, x, y_bf, steps=10)
        self.assertFalse(rep_id.accepted)
        np.testing.assert_array_equal(suh_id, qt.suh)
        np.testing.assert_array_equal(svh_id, qt.svh)

    @unittest.skipUnless(np is not None and _has_quant_lib(), "numpy and built libtf_exl3_quant required")
    def test_bridge_v3_prepared_batch_probe_and_convert_v3(self) -> None:
        import json, tempfile

        rng = np.random.default_rng(77)
        k, n = 512, 256
        x = rng.standard_normal((64, k)).astype(np.float32) * 0.25
        h = np.ascontiguousarray((x.T @ x) / 64.0 + 0.04 * np.eye(k, dtype=np.float32), dtype=np.float32)
        ws = [np.ascontiguousarray(rng.standard_normal((n, k)) * 0.04, dtype=np.float32) for _ in range(3)]
        with Exl3MetalQuantizer(workspace_mib=256) as q:
            qt = q.quantize_layer(
                ws[0], hessian=h, bits=4.0, fast_sram=True, per_group_g=True,
                intra_tile_weights=True, block_actorder=True, suh_alpha=0.125, return_weight_q=True, seed=19,
            )
            self.assertGreater(qt.stats.snr_db, 18.0)
            self.assertFalse(qt.stats.data_free)
            with q.prepare_hessian(h, k, ref_weight=ws[0], bits=4.0, suh_alpha=0.1, block_actorder=True) as prep:
                qp = q.quantize_prepared(prep, ws[1], bits=4.0, fast_sram=True, per_group_g=True)
                self.assertGreater(qp.stats.snr_db, 18.0)
                qbp = q.quantize_batch_prepared(prep, ws, bits=4.0, fast_sram=True)
                self.assertEqual(len(qbp), 3)
                for item in qbp:
                    self.assertGreater(item.stats.snr_db, 18.0)
            qb = q.quantize_batch(ws, hessians=[h, h, h], bits=4.0, fast_sram=True, per_group_g=True)
            self.assertEqual(len(qb), 3)
            proxies, snrs = q.probe_distortion(ws[0], hessian=h, widths=(2.0, 3.0, 4.0, 5.0))
            self.assertLess(proxies[5.0], proxies[4.0])
            self.assertLess(proxies[4.0], proxies[3.0])
            self.assertLess(proxies[3.0], proxies[2.0])
            self.assertGreater(snrs[5.0], snrs[2.0])

        # End-to-end convert_model with empirical_bpw + homogeneous_moe + v3 flags + batch_experts=2.
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            out = Path(td) / "out"
            src.mkdir()
            (src / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
            wtr = ShardedSafetensorsWriter(src, shard_gib=1.0)
            wtr.add_tensor("model.layers.0.self_attn.q_proj.weight", "F32", (128, 128), (rng.standard_normal((128, 128)) * 0.04).astype("<f4").tobytes())
            wtr.add_tensor("model.layers.0.mlp.experts.down_proj", "F32", (2, 128, 128), (rng.standard_normal((2, 128, 128)) * 0.04).astype("<f4").tobytes())
            wtr.finalize()
            summary = convert_model(
                src, out, target_bpw=3.5, codebook="mul1", backend="none", fast_sram=True,
                per_group_g=True, intra_tile_weights=True, block_actorder=True,
                empirical_bpw=True, homogeneous_moe=True, batch_experts=2, verbose=False,
            )
            self.assertEqual(summary["quantized_layers"], 3)
            self.assertLessEqual(summary["effective_bpw"], 3.55)


if __name__ == "__main__":
    unittest.main()
