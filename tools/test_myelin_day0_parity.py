#!/usr/bin/env python3
"""Unit tests for tools/myelin_day0_parity.py parity scoring and gating logic."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import myelin_day0_parity as p


class TestMyelinDay0Parity(unittest.TestCase):
    def _case(self, prompt: str, first: str, top: dict[str, float], text: str) -> dict:
        return {
            "prompt": prompt,
            "first_token_text": first,
            "first_top_logprobs": top,
            "text": text,
            "text_sha256": p.sha256_text(text),
        }

    def test_pass_with_logprobs_and_strict_gates(self) -> None:
        ref = [self._case("hi", " Paris", {" Paris": -0.10, " Lyon": -3.20}, " Paris is the capital.")]
        off = [self._case("hi", " Paris", {" Paris": -0.12, " Lyon": -3.18}, " Paris is the capital.")]
        on = [self._case("hi", " Paris", {" Paris": -0.12, " Lyon": -3.18}, " Paris is the capital.")]
        v = p.evaluate_parity(ref, off, on, off_receipts_http=501, on_receipts_http=200)
        self.assertTrue(v["passed"], v["reasons"])
        self.assertEqual(v["cases"][0]["logprobs_off_vs_ref"]["top1_abs_logprob_err"], 0.02)
        self.assertTrue(v["cases"][0]["tuning_on_matches_off"])

    def test_pass_greedy_without_logprobs(self) -> None:
        ref = [self._case("hi", " Paris", {" Paris": -0.10}, " Paris is the capital.")]
        off = [self._case("hi", "", {}, " Paris is the capital.")]
        on = [self._case("hi", "", {}, " Paris is the capital.")]
        v = p.evaluate_parity(ref, off, on, off_receipts_http=501, on_receipts_http=200)
        self.assertTrue(v["passed"], v["reasons"])
        self.assertTrue(v["cases"][0]["first_token_off_matches_ref"])
        self.assertTrue(v["cases"][0]["tuning_on_matches_off"])

    def test_fails_on_missing_501_or_tuning_divergence(self) -> None:
        ref = [self._case("hi", " Paris", {" Paris": -0.10}, " Paris is the capital.")]
        off = [self._case("hi", "", {}, " Paris is the capital.")]
        on = [self._case("hi", "", {}, " Paris is a city.")]
        v = p.evaluate_parity(ref, off, on, off_receipts_http=200, on_receipts_http=200, off_status_enabled=True)
        self.assertFalse(v["passed"])
        self.assertTrue(any("501" in r for r in v["reasons"]))
        self.assertTrue(any("diverged" in r for r in v["reasons"]))


if __name__ == "__main__":
    unittest.main()
