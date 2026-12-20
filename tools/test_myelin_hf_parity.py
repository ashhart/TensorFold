#!/usr/bin/env python3
"""Unit tests for tools/myelin_hf_parity.py independent HF parity scoring and gating."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import myelin_hf_parity as hp


class TestMyelinHfParity(unittest.TestCase):
    def _case(self, prompt: str, first: str, top: dict[str, float], text: str, ids: list[int] | None = None) -> dict:
        out = {
            "prompt": prompt,
            "first_token_text": first,
            "first_top_logprobs": top,
            "text": text,
            "text_sha256": hp.sha256_text(text),
        }
        if ids is not None:
            out["ids_sha256"] = hp.sha256_ids(ids)
        return out

    def test_cosine_similarity_and_logit_metrics(self) -> None:
        self.assertAlmostEqual(hp.cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 1.0, places=6)
        self.assertAlmostEqual(hp.cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, places=6)
        self.assertIsNone(hp.cosine_similarity([], []))
        self.assertIsNone(hp.cosine_similarity([0.0, 0.0], [1.0, 2.0]))

        m = hp.compute_logit_metrics(
            {" Paris": -0.10, " Lyon": -3.20, " Nice": -4.50},
            {" Paris": -0.12, " Lyon": -3.18, " Nice": -4.49},
            " Paris",
            " Paris",
        )
        self.assertTrue(m["top1_match"])
        self.assertEqual(m["overlap_count"], 3)
        self.assertEqual(m["max_abs_err"], 0.02)
        self.assertGreater(m["cosine_similarity"], 0.9999)

    def test_build_tf_command_zero_chore_on_and_opt_out_off(self) -> None:
        on_cmd = hp.build_tf_command("/bin/tf", "/models/m", 18000, tuning_on=True, cache_dir="/tmp/c", force_day0=False)
        self.assertNotIn("--myelin", on_cmd)
        self.assertNotIn("--myelin-day0", on_cmd)
        self.assertNotIn("--no-myelin", on_cmd)
        self.assertIn("--myelin-cache-dir", on_cmd)

        off_cmd = hp.build_tf_command("/bin/tf", "/models/m", 18000, tuning_on=False, cache_dir="/tmp/c", force_day0=True)
        self.assertIn("--myelin-day0", off_cmd)
        self.assertIn("--no-myelin", off_cmd)
        self.assertIn("--myelin-no-cache", off_cmd)
        self.assertNotIn("--myelin-cache-dir", off_cmd)

    def test_pass_dense_and_moe_receipts_with_logits_and_sha256(self) -> None:
        ref = [
            self._case("p0", " Paris", {" Paris": -0.05, " France": -3.10}, " Paris is the capital.", [10, 20, 30]),
            self._case("p1", " 102", {" 102": -0.02, " 101": -4.80}, " 102.", [99, 100]),
        ]
        off = [
            self._case("p0", " Paris", {" Paris": -0.06, " France": -3.08}, " Paris is the capital."),
            self._case("p1", " 102", {" 102": -0.03, " 101": -4.77}, " 102."),
        ]
        on = [
            self._case("p0", " Paris", {" Paris": -0.06, " France": -3.08}, " Paris is the capital."),
            self._case("p1", " 102", {" 102": -0.03, " 101": -4.77}, " 102."),
        ]
        v = hp.evaluate_parity(ref, off, on, off_receipts_http=501, on_receipts_http=200, off_cache_files=0)
        self.assertTrue(v["passed"], v["reasons"])
        self.assertEqual(v["exact_greedy_matches_ref_off"], 2)
        self.assertEqual(v["exact_greedy_matches_ref_on"], 2)
        self.assertEqual(v["tuning_on_matches_off_count"], 2)

    def test_fails_on_cosine_drop_max_err_cache_leak_or_tuning_drift(self) -> None:
        ref = [self._case("p0", " Paris", {" Paris": -0.10, " Lyon": -4.00}, " Paris is the capital.")]
        off = [self._case("p0", " Paris", {" Paris": -2.50, " Lyon": -0.20}, " Paris is the capital.")]
        on = [self._case("p0", " Paris", {" Paris": -0.10, " Lyon": -4.00}, " Paris is a city.")]
        v = hp.evaluate_parity(
            ref,
            off,
            on,
            off_receipts_http=200,
            on_receipts_http=200,
            off_status_enabled=True,
            off_cache_files=1,
        )
        self.assertFalse(v["passed"])
        joined = "\n".join(v["reasons"])
        self.assertIn("501", joined)
        self.assertIn("enabled=false", joined)
        self.assertIn("0 cache files", joined)
        self.assertIn("max_abs_err", joined)
        self.assertIn("cosine_similarity", joined)
        self.assertIn("diverged", joined)


if __name__ == "__main__":
    unittest.main()
