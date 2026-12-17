"""Verify vulkan_tf library and CLI lookup never resolve relative to the current working directory."""
from __future__ import annotations

import ctypes
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))
import vulkan_tf


class TestVulkanTfLookup(unittest.TestCase):
    def test_stream_parallel_with_nonempty_deltas(self) -> None:
        model_ptr = ctypes.c_void_p(1234)

        def native_stream(ptr, shared, shared_len, count, deltas, lengths, limits, temps, callback, user, stats_ptr):
            self.assertEqual(ptr, model_ptr)
            self.assertEqual(shared, b"shared")
            self.assertEqual(shared_len, len(shared))
            self.assertEqual(count.value, 2)
            self.assertEqual(list(deltas), [b"first", b"second"])
            self.assertEqual(list(lengths), [5, 6])
            self.assertEqual(list(limits), [7, 7])
            self.assertEqual(list(temps), [0.5, 0.5])
            for index, token, text in ((1, 42, "caf\u00e9"), (0, 17, "hello"), (1, 43, "!")):
                encoded = text.encode("utf-8")
                buffer = ctypes.create_string_buffer(encoded)
                self.assertEqual(callback(user, index, token, buffer, len(encoded)), 1)
            stats = ctypes.cast(stats_ptr, ctypes.POINTER(vulkan_tf._VkTfStats)).contents
            stats.prompt_tokens = 5
            stats.cached_tokens = 3
            stats.completion_tokens = 3
            stats.decode_ms = 10.0
            stats.total_ms = 12.0
            stats.tok_per_sec = 300.0
            return 0

        library = Mock(spec=["vktf_stream_parallel"])
        library.vktf_stream_parallel.side_effect = native_stream
        model = SimpleNamespace(_lib=library, _ptr=model_ptr)
        result = vulkan_tf.stream_parallel(model, "shared", ["first", "second"], max_tokens=7, temp=0.5)
        library.vktf_stream_parallel.assert_called_once()
        self.assertEqual(result.texts, ["hello", "caf\u00e9!"])
        self.assertEqual(result.token_ids, [[17], [42, 43]])
        self.assertEqual(result.prefix_tokens, 5)
        self.assertEqual(result.cached_tokens, 3)
        self.assertEqual(result.total_generated, 3)
        self.assertEqual(result.decode_ms, 10.0)
        self.assertEqual(result.total_ms, 12.0)
        self.assertEqual(result.tok_per_sec, 300.0)

    def test_ignores_cwd_relative_lib_and_cli(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vktf_cwd_trap_") as tmp:
            for rel in (
                os.path.join("zig-out", "lib", "libvulkantf.so"),
                os.path.join("zig-out", "lib", "libvulkantf.dylib"),
                os.path.join("zig-out", "bin", "vulkantf.dll"),
                os.path.join("zig-out", "bin", "vulkan_tf"),
                os.path.join("zig-out", "bin", "vulkan_tf.exe"),
                "libvulkantf.so",
                "libvulkantf.dylib",
                "vulkantf.dll",
            ):
                full = os.path.join(tmp, rel)
                os.makedirs(os.path.dirname(full), exist_ok=True)
                with open(full, "wb") as f:
                    f.write(b"trap")
            saved_cwd = os.getcwd()
            saved_env = {k: os.environ.pop(k, None) for k in ("VULKAN_TF_LIB", "VULKAN_TF_BIN")}
            try:
                os.chdir(tmp)
                trap_real = os.path.realpath(tmp)
                for cand in vulkan_tf._candidate_lib_paths():
                    self.assertFalse(
                        os.path.realpath(cand).startswith(trap_real),
                        f"CWD-relative lib candidate leaked: {cand}",
                    )
                found_bin = vulkan_tf._find_cli_bin()
                if found_bin is not None:
                    self.assertFalse(
                        os.path.realpath(found_bin).startswith(trap_real),
                        f"CWD-relative CLI binary selected: {found_bin}",
                    )
                explicit_lib = os.path.join(tmp, "explicit.so")
                os.environ["VULKAN_TF_LIB"] = explicit_lib
                self.assertEqual(vulkan_tf._candidate_lib_paths()[0], os.path.abspath(explicit_lib))
                explicit_bin = os.path.join(tmp, "zig-out", "bin", "vulkan_tf")
                os.environ["VULKAN_TF_BIN"] = explicit_bin
                self.assertEqual(vulkan_tf._find_cli_bin(), os.path.abspath(explicit_bin))
            finally:
                os.chdir(saved_cwd)
                for k, v in saved_env.items():
                    if v is not None:
                        os.environ[k] = v
                    else:
                        os.environ.pop(k, None)


if __name__ == "__main__":
    unittest.main()
