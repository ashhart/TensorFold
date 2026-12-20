#!/usr/bin/env python3
"""Unit tests for tools/copy_scan.py clean-room gate."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import copy_scan  # noqa: E402


class CopyScanTest(unittest.TestCase):
    def test_clean_original_zig_passes(self) -> None:
        lines = [
            (1, "//! Native Metal 4 kernel for TensorFold."),
            (2, "const std = @import(\"std\");"),
            (3, "pub fn main() void {}"),
        ]
        self.assertEqual(copy_scan.scan_lines("zig/src/core/example.zig", lines), [])

    def test_rejects_rival_copyright_header(self) -> None:
        lines = [(1, "// Copyright (c) 2024 Georgi Gerganov")]
        hits = copy_scan.scan_lines("zig/src/core/bad.zig", lines)
        self.assertEqual(len(hits), 1)
        self.assertIn("rival-copyright", hits[0])

    def test_rejects_explicit_copied_or_ported_comment(self) -> None:
        lines = [
            (4, "// Ported from vLLM attention kernel"),
            (8, "# copied directly from sgl-project/sglang"),
        ]
        hits = copy_scan.scan_lines("zig/src/core/bad.zig", lines)
        self.assertEqual(len(hits), 2)
        self.assertTrue(all("rival-provenance" in h for h in hits))

    def test_rejects_rival_source_tree_url(self) -> None:
        lines = [(12, "// see https://github.com/ggml-org/llama.cpp/blob/master/src/llama.cpp")]
        hits = copy_scan.scan_lines("zig/src/core/bad.zig", lines)
        self.assertEqual(len(hits), 1)
        self.assertIn("rival-source-url", hits[0])

    def test_rejects_rival_include_or_import(self) -> None:
        hits_c = copy_scan.scan_lines("zig/kernels/cuda/bad.cuh", [(1, '#include "ggml-cuda.h"')])
        hits_py = copy_scan.scan_lines("tools/bad.py", [(1, "from vllm.model_executor import layers")])
        self.assertEqual(len(hits_c), 1)
        self.assertIn("rival-include", hits_c[0])
        self.assertEqual(len(hits_py), 1)
        self.assertIn("rival-include", hits_py[0])

    def test_docs_and_self_paths_are_not_scanned(self) -> None:
        self.assertFalse(copy_scan.is_scanned_path("docs/myelin.md"))
        self.assertFalse(copy_scan.is_scanned_path("tools/copy_scan.py"))
        self.assertFalse(copy_scan.is_scanned_path("tools/test_copy_scan.py"))
        self.assertTrue(copy_scan.is_scanned_path("zig/src/server/serve.zig"))


if __name__ == "__main__":
    unittest.main()
