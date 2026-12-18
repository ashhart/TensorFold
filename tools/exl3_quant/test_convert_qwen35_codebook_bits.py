"""convert_qwen35_27b refuses a half-bit width for mcg instead of quantizing those layers with mul1."""
from __future__ import annotations

import importlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_STUBS = ("mlx", "mlx.core", "mlx.nn", "numpy", "torch", "safetensors", "safetensors.torch", "mlx_lm",
          "mlx_lm.models", "mlx_lm.models.base", "mlx_lm.models.qwen3_5")


class ConvertQwen35CodebookBitsTests(unittest.TestCase):
    def run_main(self, tmp: str, *extra: str) -> Path:
        out = Path(tmp) / "out"
        argv = ["convert_qwen35_27b.py", "--bf16-dir", str(Path(tmp) / "bf16"), "--cal-dir", tmp,
                "--out-dir", str(out), *extra]
        with mock.patch.dict(sys.modules, {name: mock.MagicMock() for name in _STUBS}):
            module = importlib.import_module("tools.exl3_quant.convert_qwen35_27b")
            with mock.patch.object(sys, "argv", argv):
                module.main()
        return out

    def test_mcg_half_bits_are_refused_before_any_output(self) -> None:
        for extra in (["--bits", "3.5"], ["--head-bits", "4.5"], ["--mtp-bits", "2.5"]):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as tmp:
                with mock.patch("sys.stderr"), self.assertRaises(SystemExit) as caught:
                    self.run_main(tmp, "--codebook", "mcg", *extra)
                self.assertEqual(caught.exception.code, 2)
                self.assertFalse((Path(tmp) / "out").exists())

    def test_whole_bits_and_mixed_codebooks_still_start(self) -> None:
        cases = (["--codebook", "mcg", "--bits", "4"], ["--codebook", "mcg", "--auto-codebook", "--bits", "3.5"],
                 ["--codebook", "mcg", "--target-bpw", "3.5", "--bits", "3.5"], ["--bits", "3.5"])
        for extra in cases:
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(FileNotFoundError):
                    self.run_main(tmp, *extra)


if __name__ == "__main__":
    unittest.main()
