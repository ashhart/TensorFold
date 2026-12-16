"""A prefill ledger run that would start no server refuses its repetition count instead of printing PASS."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "cuda_prefill_ledger.py"


class CudaPrefillLedgerRepsTests(unittest.TestCase):
    def test_reps_below_one_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            for reps in ("0", "-1"):
                out = Path(tmp) / f"evidence{reps}"
                args = ["--binary", str(Path(tmp) / "server"), "--model-dir", tmp, "--drafter", tmp,
                        "--output", str(out), "--reps", reps]
                with self.subTest(reps=reps):
                    r = subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True,
                                       timeout=60)
                    self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                    self.assertIn("--reps", r.stderr)
                    self.assertNotIn("PASS", r.stdout)
                    self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
