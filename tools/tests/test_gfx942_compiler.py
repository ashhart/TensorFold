"""Exercise the real compiler-binding checker with matching and changed identity captures."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("gfx942_compiler", ROOT / "tools/zig/check_gfx942_compiler.py")
CHECKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKER)
EXPECTED = (ROOT / "zig/src/core/contract/measurements/gfx942-compiler.txt").read_text()


class CompilerBinding(unittest.TestCase):
    def test_measured_identity_matches(self):
        CHECKER.check(EXPECTED, EXPECTED)

    def test_hip_version_change_refuses(self):
        with self.assertRaises(ValueError):
            CHECKER.check(EXPECTED.replace("7.17.26434", "7.16.26434"), EXPECTED)

    def test_clang_revision_change_refuses(self):
        with self.assertRaises(ValueError):
            CHECKER.check(EXPECTED.replace("bdc35841", "00000000"), EXPECTED)

    def test_missing_identity_refuses(self):
        with self.assertRaises(ValueError):
            CHECKER.check("", EXPECTED)


if __name__ == "__main__":
    unittest.main()
