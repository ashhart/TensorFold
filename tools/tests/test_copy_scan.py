"""Shader coverage and pinned source-provenance regressions for the copy scanner."""
import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import copy_scan


class ShaderCopyScanTests(unittest.TestCase):
    def test_shader_and_kernel_extensions_are_scanned(self):
        for suffix in ("comp", "glsl", "vert", "frag", "wgsl", "hlsl", "metal", "cu", "cuh", "hip", "cl"):
            with self.subTest(suffix=suffix):
                self.assertTrue(copy_scan.is_scanned_path(f"zig/kernels/example.{suffix}"))
                self.assertTrue(copy_scan.is_scanned_path(f"engines/demo/example.{suffix.upper()}"))

    def test_rejects_pinned_copy_and_port_comments_from_synthetic_projects(self):
        comments = (
            "// Copied from cedar-kernels commit 0123456789ab",
            "// Ported directly from cedar/shaders revision abcdef123456",
            "/* Adapted from cedar-kernels at abcdef123456 */",
            " * Translated from cedar-kernels rev 0123456789ab",
            "# borrowed from cedar-kernels commit `abcdef123456`",
        )
        for comment in comments:
            with self.subTest(comment=comment):
                hits = copy_scan.scan_lines("zig/kernels/example.comp", [(7, comment)])
                self.assertEqual(len(hits), 1)
                self.assertIn("example.comp:7: [pinned-source-provenance]", hits[0])

    def test_rejects_pinned_shader_path_header(self):
        comment = "// From cedar-shaders overlay/backend/shaders/decode.comp at abcdef123456."
        hits = copy_scan.scan_lines("zig/kernels/example.comp", [(1, comment)])
        self.assertEqual(len(hits), 1)
        self.assertIn("pinned-source-provenance", hits[0])

    def test_clean_design_and_ownership_comments_pass(self):
        comments = (
            "// Original shader, following the online softmax paper.",
            "// From a published recipe at abcdef123456, see the design discussion.",
            "// Bytes copied from the input buffer before dispatch.",
            "// State borrowed from the owner until deinit.",
            "// Copied from cedar-kernels commit abc123",
            "// Copied from cedar-kernels commit " + "a" * 41,
            "// From cedar-shaders overlay/shaders/decode.comp without a pinned revision.",
        )
        self.assertEqual(copy_scan.scan_lines("zig/kernels/example.comp", list(enumerate(comments, 1))), [])

    def scan(self, root, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = copy_scan.main(["--root", str(root), *args])
        return code, out.getvalue(), err.getvalue()

    def test_explicit_copied_comp_fails_with_location(self):
        with tempfile.TemporaryDirectory(prefix="copy-scan-shader-test-") as tmp:
            root = Path(tmp)
            shader = root / "zig/kernels/example.comp"
            shader.parent.mkdir(parents=True)
            shader.write_text("#version 450\n// Copied from cedar-kernels commit abcdef123456\n")
            code, _, err = self.scan(root, str(shader))
            self.assertEqual(code, 1)
            self.assertIn("zig/kernels/example.comp:2: [pinned-source-provenance]", err)

    def test_explicit_original_comp_passes(self):
        with tempfile.TemporaryDirectory(prefix="copy-scan-shader-test-") as tmp:
            root = Path(tmp)
            shader = root / "zig/kernels/example.comp"
            shader.parent.mkdir(parents=True)
            shader.write_text("#version 450\n// Original shader.\nvoid main() {}\n")
            code, out, err = self.scan(root, "zig/kernels/example.comp")
            self.assertEqual(code, 0)
            self.assertIn("PASS", out)
            self.assertEqual(err, "")

    def test_diff_scan_reports_new_provenance_and_leaves_unchanged_lines_alone(self):
        with tempfile.TemporaryDirectory(prefix="copy-scan-shader-test-") as tmp:
            root = Path(tmp)

            def git(*args):
                return subprocess.run(
                    ["git", "-C", str(root), "-c", "user.name=Test", "-c", "user.email=test@users.noreply.github.com",
                     "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", *args],
                    check=True, capture_output=True, text=True,
                ).stdout.strip()

            git("init", "-q")
            shader = root / "zig/kernels/example.comp"
            shader.parent.mkdir(parents=True)
            old = "// Copied from cedar-kernels commit abcdef123456\n"
            shader.write_text(old)
            git("add", ".")
            git("commit", "-qm", "Initial fixture")
            base = git("rev-parse", "HEAD")
            shader.write_text(old + "void main() {}\n")
            git("commit", "-qam", "Add original implementation")
            self.assertEqual(self.scan(root, "--base", base)[0], 0)
            shader.write_text(old + "void main() {}\n// Ported from cedar-kernels commit 1234567abcd\n")
            git("commit", "-qam", "Add synthetic provenance")
            code, _, err = self.scan(root, "--base", base)
            self.assertEqual(code, 1)
            self.assertIn("example.comp:3:", err)
            self.assertNotIn("example.comp:1:", err)

    def test_scanner_fixtures_and_documentation_are_excluded(self):
        self.assertFalse(copy_scan.is_scanned_path("tools/tests/test_copy_scan.py"))
        self.assertFalse(copy_scan.is_scanned_path("docs/shader-provenance.md"))


if __name__ == "__main__":
    unittest.main()
