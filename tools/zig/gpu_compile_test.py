"""Compiler controls fail closed and Metal compilation follows every emitted manifest row."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import gpu_compile


class CompilerControlTests(unittest.TestCase):
    def test_rejected_planted_control_passes_and_names_source_and_target(self):
        done = subprocess.CompletedProcess(["nvcc"], 1, "", "bad kernel\n")
        with patch("gpu_compile.subprocess.run", return_value=done) as run:
            self.assertEqual(0, gpu_compile.expect_failure("control.cu", "sm_89", ["nvcc", "control.cu"]))
        run.assert_called_once_with(["nvcc", "control.cu"], capture_output=True, text=True, check=False)

    def test_accepted_planted_control_fails_and_names_source_and_target(self):
        done = subprocess.CompletedProcess(["metal"], 0, "", "")
        with patch("gpu_compile.subprocess.run", return_value=done):
            with patch("gpu_compile.print") as output:
                self.assertEqual(1, gpu_compile.expect_failure("control.metal", "M5", ["metal"]))
        message = str(output.call_args)
        self.assertIn("control.metal", message)
        self.assertIn("M5", message)
        self.assertIn("accepted", message)

    def test_missing_compiler_is_a_control_failure(self):
        with patch("gpu_compile.subprocess.run", side_effect=OSError("missing nvcc")):
            self.assertEqual(1, gpu_compile.expect_failure("control.cu", "sm_80", ["nvcc"]))

    def test_every_manifest_row_keeps_language_and_math_options(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "first.metal").write_text("first")
            (root / "second.metal").write_text("second")
            manifest = (
                "first.metal\tcore\tone\tsafe\tfast\t262145\n"
                "second.metal\timage\ttwo\tsafe\tprecise\t196610\n"
            )
            (root / "manifest.tsv").write_text(manifest)
            done = subprocess.CompletedProcess(["xcrun"], 0)
            with patch("gpu_compile.subprocess.run", return_value=done) as run:
                self.assertEqual(0, gpu_compile.compile_metal("M4", root))
            self.assertEqual(2, run.call_count)
            first = run.call_args_list[0].args[0]
            second = run.call_args_list[1].args[0]
            self.assertIn("-std=metal4.1", first)
            self.assertIn("-fmetal-math-fp32-functions=fast", first)
            self.assertIn("-std=metal3.2", second)
            self.assertIn("-fmetal-math-fp32-functions=precise", second)

    def test_one_broken_runtime_library_fails_the_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "manifest.tsv").write_text("bad.metal\tcore\tbad\tsafe\tfast\t262145\n")
            with patch("gpu_compile.subprocess.run", return_value=subprocess.CompletedProcess([], 1)):
                with patch("gpu_compile.print") as output:
                    self.assertEqual(1, gpu_compile.compile_metal("M5", root))
            message = str(output.call_args)
            self.assertIn("bad.metal", message)
            self.assertIn("M5", message)


if __name__ == "__main__":
    unittest.main()
