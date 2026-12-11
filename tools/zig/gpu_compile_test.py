"""Compiler controls fail closed and Metal compilation follows every emitted manifest row."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import gpu_compile

FIXTURES = Path(__file__).resolve().parents[2] / "zig" / "tests"

# A stand-in compiler: an error at the real fixture's planted line (clang or nvcc style), or a setup error.
STAND_IN = """
import os, signal, sys
mode, args = sys.argv[1], sys.argv[2:]
if mode == "signal":
    os.kill(os.getpid(), signal.SIGKILL)
if mode == "no-output":
    out = args[args.index("-o") + 1]
    sys.exit(print(f"error: unable to open output file '{out}': 'No such file or directory'") or 1)
if mode == "flag":
    sys.exit(print("error: unknown argument: '-fmetal-math-fp32-functions=fast'") or 1)
if mode == "elsewhere":
    sys.exit(print("metal_stdlib:12:1: error: something in a header") or 1)
source = next(a for a in args if a.endswith((".metal", ".cu")))
lines = open(source).read().split("\\n")
if source.endswith(".metal"):
    line = [i for i, l in enumerate(lines, 1) if "max_total_threads_per_threadgroup" in l][1]
    print(f"{source}:{line}:3: error: duplicate attribute 'max_total_threads_per_threadgroup'")
else:
    line = next(i for i, l in enumerate(lines, 1) if "deliberately invalid" in l)
    print(f'{source}({line}): error: identifier "deliberately" is undefined')
sys.exit(1)
"""


class CompilerControlTests(unittest.TestCase):
    def test_rejected_planted_control_passes_and_names_source_and_target(self):
        done = subprocess.CompletedProcess(["nvcc"], 1, "", "control.cu(2): error: identifier is undefined\n")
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


class PlantedControlProofTests(unittest.TestCase):
    """Real subprocesses on the real planted fixtures: only the compiler's own rejection passes."""

    def run_control(self, mode: str, fixture: str, out_dir: Path, target: str = "M5") -> int:
        script = out_dir.parent / "stand_in.py"
        script.write_text(STAND_IN)
        source = str(FIXTURES / fixture)
        command = [sys.executable, str(script), mode, "-c", source, "-o", str(out_dir / "planted.out")]
        return gpu_compile.expect_failure(f"zig/tests/{fixture}", target, command)

    def test_the_real_planted_fixtures_are_rejected_at_their_planted_lines(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "out"
            out.mkdir()
            self.assertEqual(0, self.run_control("reject", "gpu_compile_control.metal", out))
            self.assertEqual(0, self.run_control("reject", "gpu_compile_control.cu", out, "sm_89"))

    def test_an_output_file_the_compiler_cannot_open_fails_the_control(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "out"
            out.mkdir()
            self.assertEqual(1, self.run_control("no-output", "gpu_compile_control.metal", out))

    def test_a_missing_output_directory_fails_before_the_compiler_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            missing = Path(temporary) / "never-made"
            with patch("gpu_compile.subprocess.run") as run:
                command = ["metal", "-c", "x.metal", "-o", str(missing / "p.air")]
                self.assertEqual(1, gpu_compile.expect_failure("zig/tests/gpu_compile_control.metal", "M5", command))
                no_path = ["nvcc", "-o"]
                self.assertEqual(1, gpu_compile.expect_failure("zig/tests/gpu_compile_control.cu", "sm_80", no_path))
            run.assert_not_called()

    def test_an_unsupported_flag_a_signal_or_an_error_elsewhere_fails_the_control(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "out"
            out.mkdir()
            for mode in ("flag", "signal", "elsewhere"):
                with self.subTest(mode=mode):
                    self.assertEqual(1, self.run_control(mode, "gpu_compile_control.metal", out))

    def test_the_output_path_is_read_from_either_spelling_of_o(self):
        self.assertEqual("a/b.air", gpu_compile.output_path(["metal", "-c", "x", "-o", "a/b.air"]))
        self.assertEqual("a/b.fatbin", gpu_compile.output_path(["nvcc", "-oa/b.fatbin"]))
        self.assertIsNone(gpu_compile.output_path(["nvcc", "x.cu"]))


if __name__ == "__main__":
    unittest.main()
