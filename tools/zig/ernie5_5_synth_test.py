"""ernie5_5_synth.py against the bytes zig/src/families/ernie5_5/synth_test.zig pins: the two fills agree."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ernie5_5_synth as s  # noqa: E402

GOLDEN = [
    ("model.layers.0.mlp.gate_proj.weight", "F8_E4M3", [14336, 4096], "cbbcb940b044c0c4"),
    ("model.layers.0.mlp.gate_proj.weight_scale_inv", "F32", [112, 32], "0000003b0000803b"),
    ("model.layers.1.block_sparse_moe.experts.0.w1.weight", "I8", [2048, 1024], "c00cdf8919e83574"),
    ("model.layers.1.block_sparse_moe.experts.0.w1.weight_scale_inv", "F8_E8M0", [2048, 64], "7778767878767576"),
    ("model.layers.0.input_layernorm.weight", "BF16", [4096], "563f4c3f883f7e3f"),
    ("model.embed_tokens.weight", "BF16", [201216, 4096], "103dd43d00bb80bb"),
    ("model.layers.0.self_attention_hyper_connection.mapping_proj.weight", "F32", [16384, 24], "0000d8bc0000b0ba"),
    ("model.layers.1.block_sparse_moe.e_score_correction_bias", "F32", [512], "0000923e0000323e"),
]
SIZE = {"I8": 1, "F8_E8M0": 1, "F8_E4M3": 1, "BF16": 2, "F32": 4}


class SynthTest(unittest.TestCase):
    def test_first_bytes_match_zig(self):
        for name, dtype, dims, hex_ in GOLDEN:
            with self.subTest(name=name):
                self.assertEqual(s.fill(name, dtype, dims, 0, 8 // SIZE[dtype]).hex(), hex_)

    def test_offset_fill_is_a_slice(self):
        name, dtype, dims, _ = GOLDEN[5]
        self.assertEqual(s.fill(name, dtype, dims, 20, 8), s.fill(name, dtype, dims, 0, 32)[40:56])

    def test_codes_are_never_nan(self):
        name, dtype, dims, _ = GOLDEN[0]
        self.assertFalse(any(b & 0x7F == 0x7F for b in s.fill(name, dtype, dims, 0, 4096)))


if __name__ == "__main__":
    unittest.main()
