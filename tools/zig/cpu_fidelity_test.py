#!/usr/bin/env python3
"""Regressions: exact fidelity rejects unequal IDs and non-finite candidate rows."""
import argparse
import json
import pathlib
import sys
import tempfile
import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
fidelity = __import__("cpu_fidelity") if np is not None else None


@unittest.skipIf(np is None, "numpy is required for cpu_fidelity_test")
class ExactFidelityTest(unittest.TestCase):
    def test_every_nonfinite_value_rejects_the_row(self):
        original_vocab = fidelity.VOCAB
        fidelity.VOCAB = 4
        try:
            for name, bits in (
                ("nan at the winning token", [0, 0, 0x7FC0, 0]),
                ("infinity at the winning token", [0, 0, 0x7F80, 0]),
                ("negative infinity elsewhere", [0xFF80, 0, 0x3F80, 0]),
            ):
                with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                    root = pathlib.Path(tmp)
                    reference = root / "reference.npy"
                    candidate = root / "candidate.bin"
                    np.save(reference, np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float64))
                    np.array(bits, dtype=np.uint16).tofile(candidate)
                    args = argparse.Namespace(case="synthetic", prompt_len=1, reference=reference,
                                              candidate=candidate, json=None)
                    with self.assertRaises(SystemExit) as caught:
                        fidelity.compare(args)
                    self.assertNotEqual(caught.exception.code, 0)
                    self.assertIn("candidate has non-finite logits", str(caught.exception))
        finally:
            fidelity.VOCAB = original_vocab

    def test_near_tie_remains_reported_but_fails_exact_comparison(self):
        original_vocab = fidelity.VOCAB
        fidelity.VOCAB = 4
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                reference = root / "reference.npy"
                candidate = root / "candidate.bin"
                result = root / "result.json"
                np.save(reference, np.array([[0.0, 0.99609375, 1.0, 0.0]], dtype=np.float64))
                np.array([0, 0x3F80, 0x3F7F, 0], dtype=np.uint16).tofile(candidate)
                args = argparse.Namespace(case="near-tie", prompt_len=1, reference=reference,
                                          candidate=candidate, json=result)
                self.assertEqual(fidelity.compare(args), 1)
                report = json.loads(result.read_text())
                self.assertEqual(report["near_ties"], 1)
                self.assertEqual(report["other_differences"], 0)
                self.assertEqual(report["agree"], 0)
        finally:
            fidelity.VOCAB = original_vocab


if __name__ == "__main__":
    unittest.main()
