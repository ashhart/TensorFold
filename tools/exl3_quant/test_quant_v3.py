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

from tools.exl3_quant.budget import LayerSpec, effective_bpw, layer_sensitivity_weight, plan_weighted_mixed_bpw
from tools.exl3_quant.quant_helpers import (
    QepAccumulator,
    absorb_bias_dc,
    adaptive_eb_shrink_hessians,
    compute_qep_target_weight,
    compute_swiglu_scales,
    load_fisher_sensitivities,
)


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


if __name__ == "__main__":
    unittest.main()
