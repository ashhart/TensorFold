"""Python 3.9+ unittest suite for tools/exl3_quant (budget, calibrate, safetensors, live ctypes)."""
from __future__ import annotations

import array
import ctypes
import json
import math
from pathlib import Path
import random
import re
import struct
import sys
import tempfile
import unittest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.exl3_quant.bridge import (
    CODEBOOK_MARKERS,
    Exl3MetalQuantizer,
    QuantStats,
    QuantizedTensor,
    TfExl3Options,
    TfExl3Result,
    _extract_array_2d,
    bits_to_halves,
    find_library,
)
from tools.exl3_quant.budget import (
    BitBudgetPlanner, LayerSpec, bit_histogram, classify_layer, effective_bpw,
    is_quantizable_tensor, is_stacked_expert_tensor, parse_rule_spec, unpack_stacked_expert_specs,
)
from tools.exl3_quant.calibrate import (
    CalibrationConfig,
    CalibrationRunner,
    HessianAccumulator,
    HessianCache,
    detect_backend,
    load_calibration_tokens,
)
from tools.exl3_quant.convert import (
    SafetensorsReader,
    ShardedSafetensorsWriter,
    _load_resume_entry,
    _save_resume_entry,
    build_arg_parser,
    build_quantization_config,
    convert_model,
    decode_to_f32_bytes,
    emit_exl3_layer,
    encode_to_f16_bytes,
    write_updated_config,
)


def _dylib_available() -> bool:
    try:
        find_library()
        return True
    except FileNotFoundError:
        return False


def _f32_to_bf16_bytes(values: list[float]) -> bytes:
    raw = struct.pack(f"<{len(values)}f", *values)
    out = bytearray(len(values) * 2)
    out[0::2] = raw[2::4]
    out[1::2] = raw[3::4]
    return bytes(out)


@unittest.skipUnless(_dylib_available(), "libtf_exl3_quant.dylib not built yet")
class TestLiveMetalBridge(unittest.TestCase):
    """End-to-end ctypes quantization tests against zig-out/lib/libtf_exl3_quant.dylib."""

    def test_quantize_layer_widths_and_codebooks(self) -> None:
        rng = random.Random(1234)
        k, n = 128, 128
        w = array.array("f", (rng.gauss(0.0, 0.04) for _ in range(k * n)))
        snrs = {}
        with Exl3MetalQuantizer() as q:
            for bits, cb in ((2.0, "mul1"), (2.5, "mul1"), (3.5, "mul1"), (4.0, "mul1"), (6.0, "mcg"), (8.0, "inst3")):
                qt = q.quantize_layer(w, bits=bits, codebook=cb, transpose_nk=True, shape=(n, k), seed=99)
                self.assertEqual(qt.k, 128)
                self.assertEqual(qt.n, 128)
                self.assertEqual(qt.codebook, cb)
                self.assertEqual(len(qt.trellis_bytes), 8 * 8 * int(round(bits * 16)) * 2)
                self.assertEqual(len(qt.suh_bytes), 128 * 2)
                self.assertEqual(len(qt.svh_bytes), 128 * 2)
                self.assertTrue(qt.stats.data_free)
                self.assertTrue(math.isfinite(qt.stats.snr_db))
                snrs[(bits, cb)] = qt.stats.snr_db
            qt_fast = q.quantize_layer(
                w, bits=4.0, codebook="mul1", transpose_nk=True, shape=(n, k), seed=99, fast_sram=True
            )
            self.assertEqual((qt_fast.k, qt_fast.n, len(qt_fast.trellis_bytes)), (128, 128, 8 * 8 * 64 * 2))
            self.assertGreater(qt_fast.stats.snr_db, 18.0)
        self.assertGreater(snrs[(4.0, "mul1")], snrs[(2.0, "mul1")] + 5.0)
        self.assertGreater(snrs[(8.0, "inst3")], snrs[(4.0, "mul1")] + 8.0)

    def test_correlated_hessian_ldlq_improves_proxy_error(self) -> None:
        rng = random.Random(2025)
        k, n = 128, 128
        w = array.array("f", (rng.gauss(0.0, 0.05) for _ in range(k * n)))
        # Build a rank-16 strongly correlated activation set X and compute H = (X^T X) / M.
        rank, m = 16, 256
        basis = [[rng.gauss(0.0, 1.0) for _ in range(k)] for _ in range(rank)]
        acc = HessianAccumulator(k)
        batch = []
        for _ in range(m):
            coeffs = [rng.gauss(0.0, 1.0) for _ in range(rank)]
            row = [sum(coeffs[r] * basis[r][c] for r in range(rank)) for c in range(k)]
            batch.append(row)
        acc.update(batch)
        h_bytes = acc.finalize_bytes()
        with Exl3MetalQuantizer() as q:
            qt_df = q.quantize_layer(w, hessian=None, bits=3.0, codebook="mul1", shape=(n, k), seed=7)
            qt_h = q.quantize_layer(w, hessian=h_bytes, bits=3.0, codebook="mul1", shape=(n, k), seed=7)
        self.assertTrue(qt_df.stats.data_free)
        self.assertFalse(qt_h.stats.data_free)
        self.assertLess(qt_h.stats.proxy_err, qt_df.stats.rel_err)

    def test_convert_model_synthetic_bf16_checkpoint(self) -> None:
        rng = random.Random(77)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src_model"
            out = Path(tmp) / "out_exl3"
            src.mkdir()
            (src / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 128}))
            writer = ShardedSafetensorsWriter(src)
            writer.add_tensor(
                "model.embed_tokens.weight",
                "BF16",
                (32, 128),
                _f32_to_bf16_bytes([rng.gauss(0.0, 0.02) for _ in range(32 * 128)]),
            )
            writer.add_tensor(
                "model.layers.0.input_layernorm.weight",
                "BF16",
                (128,),
                _f32_to_bf16_bytes([1.0] * 128),
            )
            writer.add_tensor(
                "model.layers.0.self_attn.q_proj.weight",
                "BF16",
                (128, 128),
                _f32_to_bf16_bytes([rng.gauss(0.0, 0.04) for _ in range(128 * 128)]),
            )
            writer.add_tensor(
                "model.layers.0.self_attn.q_proj.bias",
                "BF16",
                (128,),
                _f32_to_bf16_bytes([0.01] * 128),
            )
            writer.add_tensor(
                "lm_head.weight",
                "BF16",
                (128, 128),
                _f32_to_bf16_bytes([rng.gauss(0.0, 0.04) for _ in range(128 * 128)]),
            )
            writer.finalize()

            summary = convert_model(
                model_dir=src,
                out_dir=out,
                bpw=3.5,
                head_bits=6.0,
                codebook="mul1",
                backend="none",
                resume=True,
                verbose=False,
            )
            self.assertEqual(summary["quantized_layers"], 2)
            reader = SafetensorsReader(out)
            self.assertIn("model.embed_tokens.weight", reader.tensors)
            self.assertIn("model.layers.0.input_layernorm.weight", reader.tensors)
            self.assertIn("model.layers.0.self_attn.q_proj.trellis", reader.tensors)
            self.assertIn("model.layers.0.self_attn.q_proj.bias", reader.tensors)
            self.assertIn("model.layers.0.self_attn.q_proj.mul1", reader.tensors)
            self.assertEqual(reader.tensors["model.layers.0.self_attn.q_proj.trellis"].shape, (8, 8, 56))
            self.assertEqual(reader.tensors["lm_head.trellis"].shape, (8, 8, 96))
            cfg = json.loads((out / "config.json").read_text())
            self.assertEqual(cfg["quantization_config"]["quant_method"], "exl3")
            self.assertEqual(cfg["quantization_config"]["head_bits"], 6.0)

    def test_non_aligned_padding_transpose_and_post_check(self) -> None:
        rng = random.Random(314)
        k_orig, n_orig = 100, 150
        w_kn = array.array("f", (rng.gauss(0.0, 0.04) for _ in range(k_orig * n_orig)))
        with Exl3MetalQuantizer() as q:
            qt = q.quantize_layer(w_kn, bits=4.0, codebook="mcg", transpose_nk=False, shape=(k_orig, n_orig), seed=5)
        self.assertEqual((qt.stats.k_orig, qt.stats.n_orig), (100, 150))
        self.assertEqual((qt.k, qt.n), (128, 256))
        self.assertEqual(qt.trellis_shape, (8, 16, 64))
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src", Path(tmp) / "out"
            src.mkdir()
            (src / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 100}))
            w = ShardedSafetensorsWriter(src)
            w.add_tensor(
                "model.layers.0.mlp.up_proj.weight", "BF16", (150, 100),
                _f32_to_bf16_bytes([rng.gauss(0.0, 0.04) for _ in range(150 * 100)]),
            )
            w.add_tensor("model.layers.0.mlp.up_proj.bias", "BF16", (150,), _f32_to_bf16_bytes([0.02] * 150))
            w.finalize()
            summary = convert_model(src, out, bpw=4.0, codebook="mul1", backend="none", post_check=True, verbose=False)
            self.assertEqual(summary["quantized_layers"], 1)
            r = SafetensorsReader(out)
            self.assertEqual(r.tensors["model.layers.0.mlp.up_proj.trellis"].shape, (8, 16, 64))
            self.assertEqual(r.tensors["model.layers.0.mlp.up_proj.bias"].shape, (256,))
            if summary["post_check"]["ran"]:
                inspect_res = summary["post_check"]["commands"]["exl3 inspect"]
                self.assertEqual(inspect_res["returncode"], 0, inspect_res["stderr"])

    def test_convert_stacked_3d_moe_experts_and_qwen4_skips(self) -> None:
        rng = random.Random(404)
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src_moe", Path(tmp) / "out_moe"
            src.mkdir()
            (src / "config.json").write_text(json.dumps({"model_type": "qwen3_moe", "hidden_size": 128}))
            w = ShardedSafetensorsWriter(src)
            w.add_tensor("model.layers.0.mlp.gate.weight", "BF16", (4, 128), _f32_to_bf16_bytes([0.01] * (4 * 128)))
            w.add_tensor("model.layers.0.mlp.shared_expert_gate.weight", "BF16", (1, 128), _f32_to_bf16_bytes([0.1] * 128))
            w.add_tensor("model.layers.0.linear_attn.in_proj_a.weight", "BF16", (128, 128), _f32_to_bf16_bytes([0.02] * (128 * 128)))
            w.add_tensor(
                "model.layers.0.mlp.experts.gate_up_proj", "BF16", (3, 256, 128),
                _f32_to_bf16_bytes([rng.gauss(0.0, 0.04) for _ in range(3 * 256 * 128)]),
            )
            w.add_tensor(
                "model.layers.0.mlp.experts.down_proj", "BF16", (3, 128, 128),
                _f32_to_bf16_bytes([rng.gauss(0.0, 0.04) for _ in range(3 * 128 * 128)]),
            )
            w.finalize()
            summary = convert_model(
                src, out, bpw=4.0, expert_bits=2.5, codebook="mul1", backend="none",
                max_experts=2, post_check=True, verbose=False,
            )
            self.assertEqual(summary["quantized_layers"], 6)
            r = SafetensorsReader(out)
            for kept in ("model.layers.0.mlp.gate.weight", "model.layers.0.mlp.shared_expert_gate.weight",
                         "model.layers.0.linear_attn.in_proj_a.weight"):
                self.assertIn(kept, r.tensors)
            for e in (0, 1):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    tname = f"model.layers.0.mlp.experts.{e}.{proj}.trellis"
                    self.assertIn(tname, r.tensors)
                    self.assertEqual(r.tensors[tname].shape, (8, 8, 40))
            self.assertNotIn("model.layers.0.mlp.experts.2.down_proj.trellis", r.tensors)
            if summary["post_check"]["ran"]:
                inspect_res = summary["post_check"]["commands"]["exl3 inspect"]
                self.assertEqual(inspect_res["returncode"], 0, inspect_res["stderr"])
                self.assertIsNotNone(re.search(r"groups:\s+6\b", inspect_res["stdout"]))
                self.assertIsNotNone(re.search(r"bad:\s+0\b", inspect_res["stdout"]))

    def test_qwen4_recipe_codebook_markers_and_resume(self) -> None:
        try:
            import numpy as np
            import torch
            from safetensors import safe_open
            from safetensors.torch import save_file
            from tools.exl3_quant.convert_qwen4_recipe import (
                codebook_marker,
                quantize_layer_experts,
                shard_matches_codebook,
            )
        except ImportError as exc:
            self.skipTest(f"optional torch/safetensors/numpy dependency missing: {exc}")

        with self.assertRaises(ValueError):
            codebook_marker("bogus")

        self.assertIsNone(codebook_marker("inst3"))
        for cb, expected_suffix, expected_u32 in (("mul1", "mul1", 0x83DCD12D), ("mcg", "mcg", 0xCBAC1FED)):
            res = codebook_marker(cb)
            self.assertIsNotNone(res)
            assert res is not None
            suffix, tensor = res
            self.assertEqual(suffix, expected_suffix)
            self.assertEqual(tensor.dtype, torch.int32)
            self.assertEqual(tensor.shape, ())
            self.assertEqual(struct.unpack("<I", struct.pack("<i", int(tensor.item())))[0], expected_u32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bf16_dir, hess_dir, out_dir = root / "bf16", root / "hess", root / "out"
            bf16_dir.mkdir()
            hess_dir.mkdir()
            out_dir.mkdir()

            num_experts, inter, hidden = 2, 128, 128
            pfx = "model.language_model.layers.0.mlp.experts"
            gu_key, dn_key = f"{pfx}.gate_up_proj", f"{pfx}.down_proj"
            rng = np.random.default_rng(7)
            save_file(
                {
                    gu_key: torch.from_numpy(rng.normal(0.0, 0.04, (num_experts, 2 * inter, hidden)).astype(np.float32)).to(torch.bfloat16),
                    dn_key: torch.from_numpy(rng.normal(0.0, 0.04, (num_experts, hidden, inter)).astype(np.float32)).to(torch.bfloat16),
                },
                bf16_dir / "model.safetensors",
            )
            bf_wm = {gu_key: "model.safetensors", dn_key: "model.safetensors"}

            eye_h = np.eye(hidden, dtype=np.float64)
            (hess_dir / "layer_00_gate_up.h.bin").write_bytes(
                struct.pack("<8sIQ", b"TFEXL3H1", hidden, 1) + eye_h.tobytes()
            )
            eye_dn = np.broadcast_to(np.eye(inter, dtype=np.float64), (num_experts, inter, inter)).copy()
            eye_dn.tofile(hess_dir / "layer_00_down.bin")

            with Exl3MetalQuantizer(workspace_mib=256) as q:
                # 1. Quantize with mul1, verify .mul1 marker, and verify resume hits for mul1.
                sh, keys, st = quantize_layer_experts(
                    q, bf16_dir, bf_wm, hess_dir, out_dir, 0, bits=4.0, codebook="mul1", batch_experts=2,
                )
                self.assertEqual(sh, "experts-L00.safetensors")
                self.assertNotIn("resumed", st)
                self.assertTrue(shard_matches_codebook(keys, "mul1", num_experts * 3))
                self.assertFalse(shard_matches_codebook(keys, "mcg", num_experts * 3))
                self.assertFalse(shard_matches_codebook(keys, "inst3", num_experts * 3))
                _, _, st_resume = quantize_layer_experts(
                    q, bf16_dir, bf_wm, hess_dir, out_dir, 0, bits=4.0, codebook="mul1", batch_experts=2,
                )
                self.assertEqual(st_resume.get("resumed"), 1.0)

                # 2. Switching to mcg must NOT reuse the mul1 shard and must emit .mcg (0xCBAC1FED) markers.
                _, keys_mcg, st_mcg = quantize_layer_experts(
                    q, bf16_dir, bf_wm, hess_dir, out_dir, 0, bits=4.0, codebook="mcg", batch_experts=2,
                )
                self.assertNotIn("resumed", st_mcg)
                self.assertTrue(shard_matches_codebook(keys_mcg, "mcg", num_experts * 3))
                self.assertFalse(any(k.endswith(".mul1") for k in keys_mcg))
                with safe_open(out_dir / sh, framework="pt") as f:
                    for e in range(num_experts):
                        for proj in ("gate_proj", "up_proj", "down_proj"):
                            m = f.get_tensor(f"{pfx}.{e}.{proj}.mcg")
                            self.assertEqual(m.dtype, torch.int32)
                            self.assertEqual(struct.unpack("<I", struct.pack("<i", int(m.item())))[0], 0xCBAC1FED)

                # 3. Switching to inst3 must NOT reuse mcg and must emit 3 tensors/proj with no marker.
                _, keys_inst3, st_inst3 = quantize_layer_experts(
                    q, bf16_dir, bf_wm, hess_dir, out_dir, 0, bits=4.0, codebook="inst3", batch_experts=2,
                )
                self.assertNotIn("resumed", st_inst3)
                self.assertTrue(shard_matches_codebook(keys_inst3, "inst3", num_experts * 3))
                self.assertEqual(len(keys_inst3), num_experts * 3 * 3)
                self.assertFalse(any(k.endswith((".mul1", ".mcg")) for k in keys_inst3))

    def test_v2_options_refine_salience_and_fisher_sens(self) -> None:
        rng = random.Random(2026)
        k, n = 128, 128
        w = array.array("f", (rng.gauss(0.0, 0.04) for _ in range(k * n)))
        h_vals = [1.0 if r == c else 0.0 for r in range(k) for c in range(k)]
        h_bytes = struct.pack(f"<{k * k}d", *h_vals)
        sens = [64.0 if c < 32 else 1.0 for c in range(n)]
        with Exl3MetalQuantizer() as q:
            qt_base = q.quantize_layer(
                w, hessian=h_bytes, bits=3.0, codebook="mul1", shape=(n, k),
                fast_sram=True, suh_alpha=0.1, seed=42, return_weight_q=True,
            )
            qt_ref = q.quantize_layer(
                w, hessian=h_bytes, bits=3.0, codebook="mul1", shape=(n, k),
                fast_sram=True, suh_alpha=0.1, refine_pass=True, seed=42, return_weight_q=True,
            )
            qt_sens = q.quantize_layer(
                w, hessian=h_bytes, bits=4.0, codebook="mul1", shape=(n, k),
                fast_sram=True, out_sens=sens, svh_gamma=0.15, seed=42, return_weight_q=True,
            )
        self.assertFalse(qt_base.stats.data_free)
        self.assertLessEqual(qt_ref.stats.proxy_err, qt_base.stats.proxy_err + 1e-9)
        self.assertIsNotNone(qt_ref.weight_q)
        self.assertFalse(qt_sens.stats.data_free)
        self.assertGreater(qt_sens.stats.snr_db, 18.0)
        self.assertIsNotNone(qt_sens.weight_q)


if __name__ == "__main__":
    unittest.main()
