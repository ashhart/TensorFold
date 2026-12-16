import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import resume_exactness as receipt


class WarmDigestTests(unittest.TestCase):
    def run_receipt(self, reference_digest, candidate_digest):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            for name in ("base", "candidate"):
                binary = root / name / "zig-out/native/bin/tensorfold-native"
                binary.parent.mkdir(parents=True)
                binary.write_bytes(b"fixture")
            output = root / "output"
            output.mkdir()
            warm = {"content": "Warm reply", "content_sha256": "a" * 64,
                    "prompt_tokens": 5000, "cached_tokens": 0}
            main_warm = dict(warm)
            candidate_warm = dict(warm)
            if reference_digest is not None:
                main_warm["token_sha256"] = reference_digest
            if candidate_digest is not None:
                candidate_warm["token_sha256"] = candidate_digest
            fresh = {"content_sha256": "c" * 64, "token_sha256": "b" * 64,
                     "prompt_tokens": 6000, "cached_tokens": 0}
            reference = {"warm": main_warm, "fresh": fresh, "second_messages": [{"role": "user", "content": "Shared"}],
                         "server_log": "main.log", "memory": {}}
            resumed = {"warm": candidate_warm, "resumed": dict(fresh, cached_tokens=4096),
                       "server_log": "candidate.log", "memory": {}}
            for name, value in (("BASE", root / "base"), ("PROJECT", root / "candidate"),
                                ("TARGET", root / "checkpoint"), ("OUT", output)):
                stack.enter_context(patch.object(receipt.rr, name, value))
            stack.enter_context(patch.object(receipt, "OUT", output))
            for name, value in (("parse_config", None), ("gpu_preflight", {}),
                                ("git", "d" * 40), ("git_state", {})):
                stack.enter_context(patch.object(receipt.rr, name, return_value=value))
            stack.enter_context(patch.object(receipt, "main_reference", return_value=reference))
            stack.enter_context(patch.object(receipt, "resumed_run", return_value=resumed))
            with redirect_stdout(io.StringIO()):
                code = receipt.main([])
            return code, json.loads((output / "resume_exactness.json").read_text())

    def test_missing_or_empty_warm_token_digests_cannot_qualify(self):
        for digest in (None, ""):
            with self.subTest(digest=digest):
                code, result = self.run_receipt(digest, digest)
                self.assertEqual(code, 1)
                self.assertFalse(result["qualified"])
                self.assertEqual(len(result["rows"]), 4)
                self.assertTrue(all(not row["turn1_equal_to_reference"] for row in result["rows"]))

    def test_matching_digests_qualify_with_observed_cache_reuse(self):
        code, result = self.run_receipt("e" * 64, "e" * 64)
        self.assertEqual(code, 0)
        self.assertTrue(result["qualified"])
        self.assertTrue(all(row["cache_reuse_at_least_4096"] for row in result["rows"]))

    def test_mismatched_warm_tokens_still_fail(self):
        code, result = self.run_receipt("e" * 64, "f" * 64)
        self.assertEqual(code, 1)
        self.assertFalse(result["qualified"])


if __name__ == "__main__":
    unittest.main()
