"""Pure-CPU tests for Ergo EXL3 tensor planning, CPU dequantization, and Metal backend wiring."""
from __future__ import annotations

import array
import json
import os
from pathlib import Path
import struct
import sys
import unittest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.exl3_quant.bridge import dequantize_exl3, find_library
from tools.exl3_quant.budget import (
    classify_layer,
    is_quantizable_tensor,
    is_stacked_expert_tensor,
    unpack_stacked_expert_specs,
)

try:
    import numpy as _np
except ImportError:
    _np = None


def _dylib_available() -> bool:
    try:
        find_library()
        return True
    except FileNotFoundError:
        return False


class TestErgoBudgetSupport(unittest.TestCase):
    """Verify Ergo checkpoint naming and [E, K, N] stacked expert unpacking."""

    def test_ergo_classification_and_skip_rules(self) -> None:
        self.assertEqual(classify_layer("layers.0.attention.wqkv.weight"), "attn")
        self.assertEqual(classify_layer("layers.12.attention.wo.weight"), "attn")
        self.assertEqual(classify_layer("layers.0.feed_forward.up.weight"), "mlp")
        self.assertEqual(classify_layer("layers.1.feed_forward.shared_up_proj"), "mlp")
        self.assertEqual(classify_layer("layers.1.feed_forward.up_proj.0.weight"), "expert")
        self.assertEqual(classify_layer("layers.1.feed_forward.down_proj.255.weight"), "expert")
        self.assertEqual(classify_layer("output.weight"), "head")

        self.assertFalse(is_quantizable_tensor("tok_embeddings.weight", (262144, 8192)))
        self.assertFalse(is_quantizable_tensor("layers.1.feed_forward.gate_kernel.weight", (8192, 256)))
        self.assertFalse(is_quantizable_tensor("layers.1.feed_forward.router_bias.weight", (256, 64)))
        self.assertTrue(is_quantizable_tensor("layers.1.attention.wqkv.weight", (10240, 8192)))

    def test_ergo_stacked_experts_ekn_unpack(self) -> None:
        up_name = "layers.1.feed_forward.up_proj"
        dn_name = "layers.1.feed_forward.down_proj"
        self.assertTrue(is_stacked_expert_tensor(up_name, (256, 8192, 4096)))
        self.assertTrue(is_stacked_expert_tensor(dn_name, (256, 4096, 8192)))

        up_specs = unpack_stacked_expert_specs(up_name, (256, 8192, 4096), max_experts=4)
        self.assertEqual(len(up_specs), 4)
        self.assertEqual(up_specs[0].prefix, "layers.1.feed_forward.up_proj.0")
        self.assertEqual(up_specs[0].k, 8192)
        self.assertEqual(up_specs[0].n, 4096)
        self.assertEqual(up_specs[0].role, "expert")
        self.assertFalse(up_specs[0].transpose_nk)

        dn_specs = unpack_stacked_expert_specs(dn_name, (256, 4096, 8192), max_experts=2)
        self.assertEqual(dn_specs[1].prefix, "layers.1.feed_forward.down_proj.1")
        self.assertEqual((dn_specs[1].k, dn_specs[1].n), (4096, 8192))
        self.assertFalse(dn_specs[1].transpose_nk)

    def test_qwen_stacked_experts_remain_transposed(self) -> None:
        specs = unpack_stacked_expert_specs("model.layers.0.mlp.experts.down_proj", (8, 512, 256), max_experts=2)
        self.assertEqual(len(specs), 2)
        self.assertEqual(specs[0].prefix, "model.layers.0.mlp.experts.0.down_proj")
        self.assertEqual((specs[0].k, specs[0].n), (256, 512))
        self.assertTrue(specs[0].transpose_nk)


class TestCpuDequantize(unittest.TestCase):
    """Pure-CPU dequantize_exl3 verification via libtf_exl3_quant (zero Metal GPU init)."""

    @unittest.skipUnless(_dylib_available(), "libtf_exl3_quant.dylib not built")
    def test_dequantize_5bpw_mul1_transpose_consistency(self) -> None:
        k, n, bits = 128, 128, 5.0
        n_words = (k // 16) * (n // 16) * int(round(16 * bits))
        trellis = array.array("h", ((i * 733 + 17) % 65536 - 32768 for i in range(n_words)))
        f16_one = struct.unpack("<H", struct.pack("<e", 1.0))[0]
        f16_scale = struct.unpack("<H", struct.pack("<e", 0.05))[0]
        suh = array.array("H", [f16_one] * k)
        svh = array.array("H", [f16_scale] * n)

        w_kn = dequantize_exl3(trellis, suh, svh, k_pad=k, n_pad=n, bits=bits, codebook="mul1", transpose_nk=False)
        w_nk = dequantize_exl3(trellis, suh, svh, k_pad=k, n_pad=n, bits=bits, codebook="mul1", transpose_nk=True)
        if _np is not None:
            self.assertEqual(w_kn.shape, (k, n))
            self.assertEqual(w_nk.shape, (n, k))
            self.assertTrue(_np.all(_np.isfinite(w_kn)))
            self.assertTrue(_np.allclose(w_kn.T, w_nk, atol=0.0, rtol=0.0))
            self.assertGreater(float(_np.std(w_kn)), 0.005)
        else:
            self.assertEqual(len(w_kn), k * n)
            self.assertEqual(len(w_nk), k * n)

    @unittest.skipUnless(_dylib_available(), "libtf_exl3_quant.dylib not built")
    def test_dequantize_real_ergo_expert_if_present(self) -> None:
        ergo_env = os.environ.get("ERGO_EXL3_DIR")
        ergo_dir = Path(ergo_env) if ergo_env else (Path.home() / "models" / "Ergo-EXL3-5.0bpw")
        idx_path = ergo_dir / "model.safetensors.index.json"
        if not idx_path.is_file():
            self.skipTest("Ergo-EXL3-5.0bpw not available")
        wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        pfx = "layers.1.feed_forward.up_proj.0"
        shard = ergo_dir / wm[f"{pfx}.trellis"]
        with open(shard, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            base = 8 + hdr_len

            def _read_raw(name: str) -> bytes:
                e = hdr[name]
                b0, b1 = int(e["data_offsets"][0]), int(e["data_offsets"][1])
                f.seek(base + b0)
                return f.read(b1 - b0)

            trellis = _read_raw(f"{pfx}.trellis")
            suh = _read_raw(f"{pfx}.suh")
            svh = _read_raw(f"{pfx}.svh")
        w_kn = dequantize_exl3(trellis, suh, svh, k_pad=8192, n_pad=4096, bits=5.0, codebook="mul1", transpose_nk=False)
        if _np is not None:
            self.assertEqual(w_kn.shape, (8192, 4096))
            self.assertTrue(_np.all(_np.isfinite(w_kn)))
            rms = float(_np.sqrt(_np.mean(w_kn.astype(_np.float64) ** 2)))
        else:
            import math

            self.assertEqual(len(w_kn), 8192 * 4096)
            step = len(w_kn) // 4096
            sample = [w_kn[i] for i in range(0, len(w_kn), step)]
            self.assertTrue(all(math.isfinite(x) for x in sample))
            rms = math.sqrt(sum(x * x for x in sample) / len(sample))
        self.assertGreater(rms, 1e-5)
        self.assertLess(rms, 0.5)


if __name__ == "__main__":
    unittest.main()
