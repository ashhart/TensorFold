"""Unit and end-to-end tests for sparse-MoE Hessian shrinkage (tools/exl3_quant/moe_shrink.py)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))

from bridge import find_library  # noqa: E402
from calibrate import HessianCache  # noqa: E402
from convert import convert_model  # noqa: E402
from convert_cli import build_arg_parser  # noqa: E402
from moe_shrink import (  # noqa: E402
    MoeShrinkCache,
    apply_trace_ridge,
    parse_moe_expert_prefix,
    shrink_moe_down_hessian,
    shrink_moe_down_hessians,
    shrink_moe_gate_up_hessian,
    spectral_entropy_rank,
)
from safetensors_io import ShardedSafetensorsWriter  # noqa: E402


class TestMoeShrink(unittest.TestCase):
    def test_parse_moe_expert_prefix(self) -> None:
        self.assertEqual(
            parse_moe_expert_prefix("model.language_model.layers.3.mlp.experts.17.gate_proj.weight"),
            ("model.language_model.layers.3.mlp.experts", "model.language_model.layers.3.mlp", 17, "gate_up"),
        )
        self.assertEqual(
            parse_moe_expert_prefix("model.layers.0.mlp.experts.4.down_proj"),
            ("model.layers.0.mlp.experts", "model.layers.0.mlp", 4, "down"),
        )
        self.assertEqual(
            parse_moe_expert_prefix("backbone.layers.1.mixer.switch_mlp.12.fc1"),
            ("backbone.layers.1.mixer.switch_mlp", "backbone.layers.1.mixer", 12, "gate_up"),
        )
        self.assertEqual(
            parse_moe_expert_prefix("backbone.layers.1.mixer.switch_mlp.12.fc2"),
            ("backbone.layers.1.mixer.switch_mlp", "backbone.layers.1.mixer", 12, "down"),
        )
        self.assertEqual(
            parse_moe_expert_prefix("model.layers.2.feed_forward.up_proj.9"),
            ("model.layers.2.feed_forward", "model.layers.2.feed_forward", 9, "gate_up"),
        )
        self.assertEqual(
            parse_moe_expert_prefix("model.layers.2.feed_forward.down_proj.9"),
            ("model.layers.2.feed_forward", "model.layers.2.feed_forward", 9, "down"),
        )
        self.assertIsNone(parse_moe_expert_prefix("model.layers.0.self_attn.q_proj"))
        self.assertIsNone(parse_moe_expert_prefix("model.layers.0.mlp.shared_expert.gate_proj"))
        self.assertIsNone(parse_moe_expert_prefix("model.layers.0.mlp.gate"))

    def test_cli_flags_default_off_and_parse(self) -> None:
        parser = build_arg_parser()
        args_default = parser.parse_args(["/tmp/m", "--out", "/tmp/o"])
        self.assertEqual(args_default.moe_shrink_tau, 0.0)
        self.assertAlmostEqual(args_default.moe_shrink_sigma_reg, 0.025)
        self.assertIsNone(args_default.moe_shrink_min_rank)
        args_on = parser.parse_args([
            "/tmp/m", "--out", "/tmp/o",
            "--moe-shrink-tau", "8000",
            "--moe-shrink-sigma-reg", "0.03",
            "--moe-shrink-min-rank", "180",
        ])
        self.assertAlmostEqual(args_on.moe_shrink_tau, 8000.0)
        self.assertAlmostEqual(args_on.moe_shrink_sigma_reg, 0.03)
        self.assertAlmostEqual(args_on.moe_shrink_min_rank, 180.0)

    @unittest.skipUnless(np is not None, "numpy required")
    def test_spectral_entropy_rank_exact_bounds(self) -> None:
        d = 64
        self.assertAlmostEqual(spectral_entropy_rank(np.eye(d), sigma_reg=0.0), float(d), places=6)
        low = np.zeros((d, d), dtype=np.float64)
        for i in range(4):
            low[i, i] = 1.0
        self.assertAlmostEqual(spectral_entropy_rank(low, sigma_reg=0.0), 4.0, places=6)
        self.assertLess(spectral_entropy_rank(low, sigma_reg=0.025), 10.0)
        self.assertEqual(spectral_entropy_rank(np.zeros((d, d), dtype=np.float64)), 0.0)

    @unittest.skipUnless(np is not None, "numpy required")
    def test_gate_up_shrinkage_exact_formula_and_dead_rescue(self) -> None:
        rng = np.random.default_rng(101)
        d = 64
        a = rng.standard_normal((256, d))
        b = rng.standard_normal((256, d)) * 1.5
        h_gu = (a.T @ a) / 256.0
        h_mlp = (b.T @ b) / 256.0
        n_tok = 2000
        tau = 8000.0
        sigma = 0.025

        out, info = shrink_moe_gate_up_hessian(
            h_gu, n_tokens=n_tok, h_mlp_in=h_mlp, tau=tau, sigma_reg=sigma, min_entropy_rank=0.0,
        )
        want_blend = (n_tok * h_gu + tau * h_mlp) / (n_tok + tau)
        want = apply_trace_ridge(want_blend, sigma)
        np.testing.assert_allclose(out, want, rtol=1e-12, atol=1e-12)
        self.assertEqual(info["mode"], "shrink_mlp_in")
        self.assertAlmostEqual(info["weight_prior"], 0.8, places=12)
        self.assertFalse(info["specialist"])

        # Dead expert gets rescued with ridge-damped mlp_in prior.
        out_dead, info_dead = shrink_moe_gate_up_hessian(
            np.zeros((d, d)), n_tokens=0, h_mlp_in=h_mlp, tau=tau, sigma_reg=sigma,
        )
        np.testing.assert_allclose(out_dead, apply_trace_ridge(h_mlp, sigma), rtol=1e-12, atol=1e-12)
        self.assertEqual(info_dead["mode"], "prior_dead")

    @unittest.skipUnless(np is not None, "numpy required")
    def test_specialist_entropy_rank_guard_and_token_regimes(self) -> None:
        rng = np.random.default_rng(202)
        d = 64
        # Rank-3 specialist subspace vs isotropic mlp_in prior.
        u = rng.standard_normal((d, 3))
        h_spec = u @ u.T
        h_mlp = np.eye(d, dtype=np.float64) * 5.0
        self.assertLess(spectral_entropy_rank(h_spec, 0.025), 16.0)

        # 1. Specialist with >= 2000 tokens keeps own subspace + base sigma_reg (no mlp_in mixing).
        out_hi, info_hi = shrink_moe_gate_up_hessian(
            h_spec, n_tokens=4000, h_mlp_in=h_mlp, tau=8000.0, sigma_reg=0.025,
        )
        self.assertTrue(info_hi["specialist"])
        self.assertEqual(info_hi["mode"], "specialist_ridge")
        np.testing.assert_allclose(out_hi, apply_trace_ridge(h_spec, 0.025), rtol=1e-12, atol=1e-12)

        # 2. Specialist with 32 <= n < 2000 scales sigma_reg by 2000 / n (capped at 0.25).
        out_mid, info_mid = shrink_moe_gate_up_hessian(
            h_spec, n_tokens=1000, h_mlp_in=h_mlp, tau=8000.0, sigma_reg=0.025,
        )
        self.assertTrue(info_mid["specialist"])
        self.assertAlmostEqual(info_mid["sigma_reg"], 0.05, places=12)
        np.testing.assert_allclose(out_mid, apply_trace_ridge(h_spec, 0.05), rtol=1e-12, atol=1e-12)

        # 3. Well-sampled low-rank specialist at n=300 preserves subspace via capped adaptive ridge.
        out_300, info_300 = shrink_moe_gate_up_hessian(
            h_spec, n_tokens=300, h_mlp_in=h_mlp, tau=8000.0, sigma_reg=0.025,
        )
        self.assertTrue(info_300["specialist"])
        self.assertEqual(info_300["mode"], "specialist_ridge")
        self.assertAlmostEqual(info_300["sigma_reg"], 0.025 * (2000.0 / 300.0), places=12)
        np.testing.assert_allclose(out_300, apply_trace_ridge(h_spec, info_300["sigma_reg"]), rtol=1e-12, atol=1e-12)

        # 4. Starved expert (n < 64) with a valid prior shrinks into H_mlp_in rather than dropping to I.
        out_starved, info_starved = shrink_moe_gate_up_hessian(
            h_spec, n_tokens=20, h_mlp_in=h_mlp, tau=8000.0, sigma_reg=0.025,
        )
        self.assertFalse(info_starved["specialist"])
        self.assertEqual(info_starved["mode"], "shrink_mlp_in")

        # 5. Degenerate n < 32 specialist without a prior (or explicit override) falls back to identity.
        out_lo, info_lo = shrink_moe_gate_up_hessian(
            h_spec, n_tokens=16, h_mlp_in=None, tau=8000.0, sigma_reg=0.025,
        )
        self.assertTrue(info_lo["specialist"])
        self.assertEqual(info_lo["mode"], "specialist_identity")
        np.testing.assert_allclose(out_lo, np.eye(d, dtype=np.float64), rtol=0.0, atol=0.0)

    @unittest.skipUnless(np is not None, "numpy required")
    def test_down_diagonal_shrinkage_exact_and_batch(self) -> None:
        rng = np.random.default_rng(303)
        d = 32
        x0 = rng.standard_normal((64, d)) * np.linspace(0.5, 4.0, d)
        x1 = rng.standard_normal((64, d))
        h0 = (x0.T @ x0) / 64.0
        h1 = (x1.T @ x1) / 64.0
        n0, tau, sigma = 2000, 8000.0, 0.025

        out0, info0 = shrink_moe_down_hessian(h0, n_tokens=n0, tau=tau, sigma_reg=sigma)
        want0 = apply_trace_ridge((n0 * h0 + tau * np.diag(np.diag(h0))) / (n0 + tau), sigma)
        np.testing.assert_allclose(out0, want0, rtol=1e-12, atol=1e-12)
        self.assertEqual(info0["mode"], "shrink_diag")
        # Off-diagonal energy is shrunk by n / (n + tau) = 0.2 while diagonal preserves per-neuron variance.
        off_orig = np.linalg.norm(h0 - np.diag(np.diag(h0)))
        off_out = np.linalg.norm(out0 - np.diag(np.diag(out0)))
        self.assertAlmostEqual(off_out / off_orig, 0.2, places=6)

        stack = np.stack([h0, h1, np.zeros((d, d))], axis=0)
        shrunk_all, stats = shrink_moe_down_hessians(
            stack, n_samples=[2000, 16, 0], tau=tau, sigma_reg=sigma, specialist_mask=[False, True, False],
        )
        np.testing.assert_allclose(shrunk_all[0], want0, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(shrunk_all[1], np.eye(d), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(shrunk_all[2], np.eye(d), rtol=0.0, atol=0.0)
        self.assertEqual(stats["moe_shrink_specialists"], 1.0)
        self.assertEqual(stats["moe_shrink_identity"], 2.0)

        # Unknown n_samples (legacy raw binary without counts) still shrinks smoothly without failing.
        shrunk_unk, stats_unk = shrink_moe_down_hessians(stack[:2], n_samples=None, tau=tau, sigma_reg=sigma)
        self.assertGreater(stats_unk["moe_shrink_w_avg"], 0.09)
        self.assertTrue(np.all(np.isfinite(shrunk_unk)))

    @unittest.skipUnless(np is not None, "numpy required")
    def test_moe_shrink_cache_streaming_prior_specialist_propagation_and_rescue(self) -> None:
        rng = np.random.default_rng(404)
        d = 64
        x0 = rng.standard_normal((256, d))
        h0 = (x0.T @ x0) / 256.0
        u_spec = rng.standard_normal((d, 2))
        h1_spec = u_spec @ u_spec.T
        xd0 = rng.standard_normal((64, 32))
        hd0 = (xd0.T @ xd0) / 64.0
        xd1 = rng.standard_normal((64, 32))
        hd1 = (xd1.T @ xd1) / 64.0

        with tempfile.TemporaryDirectory() as td:
            cache = HessianCache(td)
            p_base = "model.layers.0.mlp.experts"
            cache.save(f"{p_base}.0.gate_proj", h0, d, n_samples=6000)
            cache.save(f"{p_base}.1.gate_proj", h1_spec, d, n_samples=300)
            cache.save(f"{p_base}.0.down_proj", hd0, 32, n_samples=6000)
            cache.save(f"{p_base}.1.down_proj", hd1, 32, n_samples=300)
            # Expert 2 has zero tokens (missing from cache) while layer 1 is completely uncalibrated.
            prefixes = [
                f"{p_base}.0.gate_proj", f"{p_base}.1.gate_proj", f"{p_base}.2.gate_proj",
                f"{p_base}.0.down_proj", f"{p_base}.1.down_proj", f"{p_base}.2.down_proj",
                "model.layers.1.mlp.experts.0.gate_proj",
                "model.layers.1.mlp.experts.0.down_proj",
            ]
            sc = MoeShrinkCache(cache, prefixes, tau=8000.0, sigma_reg=0.025)

            # Streaming prior equals exact token-weighted average (6000*h0 + 300*h1_spec) / 6300.
            want_prior = (6000.0 * h0 + 300.0 * h1_spec) / 6300.0
            h0_out, i0 = sc.load_hessian(f"{p_base}.0.gate_proj", k_hint=d)
            self.assertEqual(i0["mode"], "shrink_mlp_in")
            np.testing.assert_allclose(
                h0_out, apply_trace_ridge((6000.0 * h0 + 8000.0 * want_prior) / 14000.0, 0.025),
                rtol=1e-11, atol=1e-11,
            )

            # Expert 1 is a low-entropy specialist with n=300 -> adaptive ridge, and propagates to down_proj.
            h1_out, i1 = sc.load_hessian(f"{p_base}.1.gate_proj", k_hint=d)
            self.assertEqual(i1["mode"], "specialist_ridge")
            self.assertAlmostEqual(i1["sigma_reg"], 0.025 * (2000.0 / 300.0), places=12)
            np.testing.assert_allclose(h1_out, apply_trace_ridge(h1_spec, i1["sigma_reg"]), rtol=1e-12, atol=1e-12)
            hd1_out, id1 = sc.load_hessian(f"{p_base}.1.down_proj", k_hint=32)
            self.assertEqual(id1["mode"], "specialist_ridge")
            np.testing.assert_allclose(hd1_out, apply_trace_ridge(hd1, id1["sigma_reg"]), rtol=1e-12, atol=1e-12)

            # Missing expert 2 in calibrated layer 0 is rescued (prior for gate_up, identity for down).
            h2_out, i2 = sc.load_hessian(f"{p_base}.2.gate_proj", k_hint=d)
            self.assertEqual(i2["mode"], "prior_missing")
            np.testing.assert_allclose(h2_out, apply_trace_ridge(want_prior, 0.025), rtol=1e-11, atol=1e-11)
            hd2_out, id2 = sc.load_hessian(f"{p_base}.2.down_proj", k_hint=32)
            self.assertEqual(id2["mode"], "identity_missing")
            np.testing.assert_allclose(hd2_out, np.eye(32), rtol=0.0, atol=0.0)

            # Uncalibrated layer 1 returns None (stays cleanly data-free).
            h_uncal, _ = sc.load_hessian("model.layers.1.mlp.experts.0.gate_proj", k_hint=d)
            hd_uncal, _ = sc.load_hessian("model.layers.1.mlp.experts.0.down_proj", k_hint=32)
            self.assertIsNone(h_uncal)
            self.assertIsNone(hd_uncal)

    @unittest.skipUnless(np is not None and find_library() is not None, "numpy + native exl3_quant lib required")
    def test_convert_model_moe_shrink_end_to_end_stacked_and_unpacked(self) -> None:
        rng = np.random.default_rng(505)
        d = 128
        # Stacked 3D experts [2, 128, 128] down_proj + unpacked 2D experts 0..1 gate/up.
        w_dn = (rng.standard_normal((2, d, d)) * 0.05).astype(np.float32)
        w_g0 = (rng.standard_normal((d, d)) * 0.05).astype(np.float32)
        w_u0 = (rng.standard_normal((d, d)) * 0.05).astype(np.float32)
        w_g1 = (rng.standard_normal((d, d)) * 0.05).astype(np.float32)
        w_u1 = (rng.standard_normal((d, d)) * 0.05).astype(np.float32)
        x_full = rng.standard_normal((512, d)).astype(np.float64)
        h_full = (x_full.T @ x_full) / 512.0
        x_starved = rng.standard_normal((4, d)).astype(np.float64)
        h_starved = (x_starved.T @ x_starved) / 4.0

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            src.mkdir()
            (src / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
            wtr = ShardedSafetensorsWriter(src, shard_gib=1.0)
            pfx = "model.layers.0.mlp.experts"
            wtr.add_tensor(f"{pfx}.down_proj", "F32", (2, d, d), w_dn.astype("<f4").tobytes())
            wtr.add_tensor(f"{pfx}.0.gate_proj.weight", "F32", (d, d), w_g0.astype("<f4").tobytes())
            wtr.add_tensor(f"{pfx}.0.up_proj.weight", "F32", (d, d), w_u0.astype("<f4").tobytes())
            wtr.add_tensor(f"{pfx}.1.gate_proj.weight", "F32", (d, d), w_g1.astype("<f4").tobytes())
            wtr.add_tensor(f"{pfx}.1.up_proj.weight", "F32", (d, d), w_u1.astype("<f4").tobytes())
            wtr.finalize()

            hdir = root / "hess"
            cache = HessianCache(hdir)
            cache.save(f"{pfx}.0.down_proj", h_full, d, n_samples=4000)
            # Expert 1 down_proj is missing (dead expert rescue in batch_experts=2).
            cache.save(f"{pfx}.0.gate_proj", h_full, d, n_samples=4000)
            cache.save(f"{pfx}.0.up_proj", h_full, d, n_samples=4000)
            cache.save(f"{pfx}.1.gate_proj", h_starved, d, n_samples=1000)
            cache.save(f"{pfx}.1.up_proj", h_starved, d, n_samples=1000)

            out_dir = root / "out"
            summary = convert_model(
                src, out_dir, bpw=3.0, backend="none", hessian_cache=str(hdir),
                batch_experts=2, fast_sram=True, seed=23, moe_shrink_tau=8000.0, verbose=False,
            )
            self.assertEqual(summary["quantized_layers"], 6)
            by_name = {r["name"]: r for r in summary["layers"]}
            self.assertEqual(by_name[f"{pfx}.0.down_proj"].get("moe_shrink_mode"), "shrink_diag")
            self.assertEqual(by_name[f"{pfx}.1.down_proj"].get("moe_shrink_mode"), "identity_missing")
            self.assertEqual(by_name[f"{pfx}.0.gate_proj"].get("moe_shrink_mode"), "shrink_mlp_in")
            self.assertEqual(by_name[f"{pfx}.0.up_proj"].get("moe_shrink_mode"), "shrink_mlp_in")
            # Starved rank-4 expert 1 triggers specialist ridge (low entropy rank, n=1000).
            self.assertEqual(by_name[f"{pfx}.1.gate_proj"].get("moe_shrink_mode"), "specialist_ridge")
            self.assertEqual(by_name[f"{pfx}.1.up_proj"].get("moe_shrink_mode"), "specialist_ridge")


if __name__ == "__main__":
    unittest.main()
