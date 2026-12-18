"""convert_qwen4_recipe resume: an experts shard is reused only at the bit widths this run asks for."""
from __future__ import annotations

import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

EXPERTS = 2
PFX = "model.language_model.layers.0.mlp.experts"
MODULE = "tools.exl3_quant.convert_qwen4_recipe"


class Requantized(Exception):
    pass


class FakeShards:
    """safe_open over a 4-bit mul1 experts shard (trellis last dim 16 * bits) and the bf16 source."""

    def __init__(self, path, framework):
        self.shard = Path(path).name.startswith("experts-")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def keys(self):
        return [f"{PFX}.{e}.{p}.{t}" for e in range(EXPERTS) for p in ("gate_proj", "up_proj", "down_proj")
                for t in ("trellis", "suh", "svh", "mul1")]

    def get_slice(self, key):
        shape = [8, 8, 64] if self.shard else [EXPERTS, 256, 128]
        return types.SimpleNamespace(get_shape=lambda: shape)

    def get_tensor(self, key):
        raise Requantized(key)


class Qwen4RecipeResumeBits(unittest.TestCase):
    def resume(self, gu_bits, dn_bits):
        stubs = {name: types.ModuleType(name) for name in ("numpy", "torch", "safetensors", "safetensors.torch")}
        stubs["safetensors"].safe_open = FakeShards
        stubs["safetensors.torch"].save_file = lambda *args, **kwargs: None
        with mock.patch.dict(sys.modules, stubs), tempfile.TemporaryDirectory() as tmp:
            sys.modules.pop(MODULE, None)
            recipe = importlib.import_module(MODULE)
            out = Path(tmp)
            (out / "experts-L00.safetensors").write_bytes(b"shard from an earlier run")
            return recipe.quantize_layer_experts(None, out, {f"{PFX}.gate_up_proj": "model.safetensors"}, out, out, 0,
                                                 gu_bits=gu_bits, dn_bits=dn_bits, codebook="mul1")[2]

    def test_same_bits_resume(self):
        self.assertEqual(self.resume(4.0, 4.0), {"resumed": 1.0})

    def test_other_bits_requantize(self):
        for gu_bits, dn_bits in ((3.0, 3.0), (4.0, 5.0), (3.5, 4.0)):
            with self.subTest(gu_bits=gu_bits, dn_bits=dn_bits), self.assertRaises(Requantized):
                self.resume(gu_bits, dn_bits)


if __name__ == "__main__":
    unittest.main()
