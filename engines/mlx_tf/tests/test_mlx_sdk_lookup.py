"""Verify mlx_tf library lookup never resolves relative to the current working directory."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))
import mlx_tf


class TestMlxTfLookup(unittest.TestCase):
    def test_ignores_cwd_relative_dylib(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mlxtf_cwd_trap_") as tmp:
            for rel in (
                os.path.join("zig-out", "lib", "libmlxtf.dylib"),
                os.path.join("tensorfold", "zig-out", "lib", "libmlxtf.dylib"),
            ):
                full = os.path.join(tmp, rel)
                os.makedirs(os.path.dirname(full), exist_ok=True)
                with open(full, "wb") as f:
                    f.write(b"trap")
            saved_cwd = os.getcwd()
            saved_env = os.environ.pop("MLX_TF_LIB", None)
            try:
                os.chdir(tmp)
                trap_real = os.path.realpath(tmp)
                cands = mlx_tf._candidate_lib_paths()
                for cand in cands:
                    self.assertFalse(
                        os.path.realpath(cand).startswith(trap_real),
                        f"CWD-relative dylib candidate leaked: {cand}",
                    )
                explicit = os.path.join(tmp, "explicit.dylib")
                os.environ["MLX_TF_LIB"] = explicit
                self.assertEqual(mlx_tf._candidate_lib_paths()[0], explicit)
            finally:
                os.chdir(saved_cwd)
                if saved_env is not None:
                    os.environ["MLX_TF_LIB"] = saved_env
                else:
                    os.environ.pop("MLX_TF_LIB", None)


if __name__ == "__main__":
    unittest.main()
