"""quality_receipt run: a path named twice is refused before either arm is collected, not after both."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from quality_receipt_fixture import PROVENANCE  # noqa: E402
sys.path.insert(0, str(HERE.parent / "quality_receipt"))

spec = importlib.util.spec_from_file_location("qr_main_dup_paths", HERE.parent / "quality_receipt" / "__main__.py")
qr_main = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qr_main)


class DuplicatePaths(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "launches a POSIX shell stand-in for the binary")
    def test_run_refuses_a_path_named_twice_before_collecting(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            fake = tmp / "tensorfold"
            fake.write_text(f"#!/bin/sh\nexec {sys.executable} {HERE / 'quality_receipt_fixture.py'} \"$@\"\n")
            fake.chmod(0o755)
            out = tmp / "out"
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                code = qr_main.main(["run", "--out", str(out), "--bin", str(fake), "--model", "toy",
                                     "--paths", "prompt,prompt", "--head", PROVENANCE["head"], "--device", "stub-0",
                                     "--checkpoint", "toy@0001", "--tokens", "8", "--needle-tokens", "6",
                                     "--needle-lengths", "700"])
            self.assertEqual(code, 2, err.getvalue())
            self.assertIn("--paths", err.getvalue())
            self.assertFalse((out / "reference.json").exists())
            self.assertFalse((out / "optin.json").exists())


if __name__ == "__main__":
    unittest.main()
