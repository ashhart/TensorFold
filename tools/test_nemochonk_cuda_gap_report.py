#!/usr/bin/env python3
"""Unit tests for tools/nemochonk_cuda_gap_report.py."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
REPO_DIR = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import nemochonk_cuda_gap_report as gap


def _build_receipt(
    *,
    chip: str = "gb10",
    checkpoint_id: str = "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    world_size: int = 1,
    draft: bool = False,
    head_tok_s: float = 22.75,
    extra_env: dict | None = None,
    claim: str = "Unit test bit-exact decode measurement",
    drop_exactness: bool = False,
    corrupt_prompt: bool = False,
) -> dict:
    h1, h2, halt = "a" * 64, "b" * 64, "c" * 64
    prompts = {
        "p1": {
            "base": {"tokens": 128, "complete": True, "token_sha256": h1, "tok_s": head_tok_s},
            "head": {"tokens": 128, "complete": True, "token_sha256": ("f" * 64 if corrupt_prompt else h1), "tok_s": head_tok_s},
            "token_equal": not corrupt_prompt,
        },
        "p2": {
            "base": {"tokens": 128, "complete": True, "token_sha256": h2, "tok_s": head_tok_s},
            "head": {"tokens": 128, "complete": True, "token_sha256": h2, "tok_s": head_tok_s},
            "token_equal": True,
        },
    }
    env = {"chip": chip, "os": "linux", "arch": "aarch64", "checkpoint_id": checkpoint_id, "world_size": world_size, "draft": draft}
    if extra_env:
        env.update(extra_env)
    rec = {
        "schema": 1,
        "pack_id": "tf-receipt-v1",
        "claim": claim,
        "environment": env,
        "control": {"prompt_id": "p1", "base_token_sha256": h1, "alt_token_sha256": halt, "diverged": True},
        "draft_check": {"prompt_id": "p1", "plain_token_sha256": h1, "draft_token_sha256": h1, "equal": True} if draft else None,
        "summary": {"mean_base_tok_s": head_tok_s, "mean_head_tok_s": head_tok_s, "gain_pct": 0.0, "base_noise_pct": 0.1},
        "prompts": prompts,
    }
    if not drop_exactness:
        rec["exactness_sha256"] = gap.exactness_digest(prompts)
    rec["receipt_sha256"] = gap.receipt_digest(rec)
    return rec


class NemoChonkCudaGapReportTests(unittest.TestCase):
    def test_nemochonk_sm121_analytical_ms_and_tps_gap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "nemochonk-gb10.json"
            p.write_text(json.dumps(_build_receipt(chip="gb10", head_tok_s=22.75)), encoding="utf-8")
            row = gap.analyze_file(p, target_util_pct=80.0)
            assert row is not None
            self.assertTrue(row.exactness_ok)
            self.assertTrue(row.kv_verified)
            self.assertEqual(row.arch, "sm_121")
            self.assertEqual(row.peak_bw_gbs, 273.0)
            self.assertEqual(row.active_bytes_gb, 6.0)
            self.assertAlmostEqual(row.roofline_tok_s, 45.5, places=3)
            self.assertAlmostEqual(row.roofline_ms_tok, 21.978, places=3)
            self.assertAlmostEqual(row.measured_ms_tok, 43.956, places=3)
            self.assertAlmostEqual(row.bw_util_pct, 50.0, places=2)
            self.assertAlmostEqual(row.gap_roofline_tok_s, 22.75, places=3)
            self.assertAlmostEqual(row.gap_roofline_ms_tok, 21.978, places=3)
            self.assertAlmostEqual(row.target_tok_s, 36.4, places=3)
            self.assertGreater(row.gap_target_ms_tok, 16.0)

    def test_sm120_blackwell_pro6000_1792_math(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "nemochonk-pro6000.json"
            p.write_text(json.dumps(_build_receipt(chip="rtx-pro-6000-blackwell-maxq", head_tok_s=149.333)), encoding="utf-8")
            row = gap.analyze_file(p)
            assert row is not None
            self.assertTrue(row.exactness_ok)
            self.assertEqual(row.arch, "sm_120")
            self.assertEqual(row.peak_bw_gbs, 1792.0)
            self.assertAlmostEqual(row.roofline_tok_s, 298.667, places=3)
            self.assertAlmostEqual(row.roofline_ms_tok, 3.348, places=3)
            self.assertAlmostEqual(row.bw_util_pct, 50.0, places=1)

    def test_sm120_rtx_pro_5000_uses_1344_gbs_tier_and_splits_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p5000 = Path(td) / "pro5000.json"
            p6000 = Path(td) / "pro6000.json"
            p5000.write_text(json.dumps(_build_receipt(chip="rtx-pro-5000-blackwell", head_tok_s=112.0)), encoding="utf-8")
            p6000.write_text(json.dumps(_build_receipt(chip="NVIDIA RTX PRO 6000 Blackwell", head_tok_s=149.333)), encoding="utf-8")
            r5000 = gap.analyze_file(p5000)
            r6000 = gap.analyze_file(p6000)
            assert r5000 is not None and r6000 is not None
            self.assertEqual(r5000.arch, "sm_120")
            self.assertEqual(r5000.peak_bw_gbs, 1344.0)
            self.assertAlmostEqual(r5000.roofline_tok_s, 224.0, places=3)
            self.assertAlmostEqual(r5000.bw_util_pct, 50.0, places=1)
            self.assertEqual(r6000.peak_bw_gbs, 1792.0)
            summary = gap.summarize_best([r5000, r6000])
            self.assertEqual(len(summary), 2)
            self.assertEqual({row["peak_bw_gbs"] for row in summary}, {1344.0, 1792.0})

    def test_sm100_b200_and_gb200_classify_8000_gbs_not_sm120(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for chip in ("NVIDIA B200 Blackwell", "gb200"):
                p = Path(td) / f"{chip.replace(' ', '_')}.json"
                p.write_text(json.dumps(_build_receipt(chip=chip, head_tok_s=666.667)), encoding="utf-8")
                row = gap.analyze_file(p)
                assert row is not None
                self.assertTrue(row.exactness_ok)
                self.assertEqual(row.arch, "sm_100")
                self.assertEqual(row.peak_bw_gbs, 8000.0)
                self.assertAlmostEqual(row.roofline_tok_s, 1333.333, places=2)
                self.assertAlmostEqual(row.bw_util_pct, 50.0, places=1)

    def test_refuses_lossy_kv_cache_and_fast_math_flags_fail_closed(self) -> None:
        cases = [
            ({"kv_cache": "fp8"}, "Test plain run"),
            ({"kv_precision": "q4_0"}, "Test plain run"),
            ({"allow_lossy": True}, "Test plain run"),
            ({"serve_args": ["--kv-cache", "fp8"]}, "Test plain run"),
            ({"serve_args": ["--prompt-precision", "int8"]}, "Test plain run"),
            ({"serve_args": ["--layer-skip", "2"]}, "Test plain run"),
            ({}, "Run with --use_fast_math enabled"),
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, (extra_env, claim) in enumerate(cases):
                p = Path(td) / f"lossy-{idx}.json"
                p.write_text(json.dumps(_build_receipt(extra_env=extra_env, claim=claim)), encoding="utf-8")
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = gap.main([str(p), "--format", "json"])
                self.assertEqual(rc, 1, msg=f"case {idx} should fail closed")
                payload = json.loads(buf.getvalue())
                self.assertEqual(payload["failure_count"], 1)
                self.assertFalse(payload["receipts"][0]["kv_verified"])

    def test_refuses_missing_exactness_hash_and_prompt_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "no-exact.json"
            p1.write_text(json.dumps(_build_receipt(drop_exactness=True)), encoding="utf-8")
            r1 = gap.analyze_file(p1)
            assert r1 is not None
            self.assertFalse(r1.exactness_ok)
            self.assertTrue(any("exactness_sha256" in e for e in r1.errors))

            p2 = Path(td) / "bad-prompt.json"
            p2.write_text(json.dumps(_build_receipt(corrupt_prompt=True)), encoding="utf-8")
            r2 = gap.analyze_file(p2)
            assert r2 is not None
            self.assertFalse(r2.exactness_ok)
            self.assertTrue(any("token_sha256 mismatch" in e for e in r2.errors))

    def test_refuses_nonfinite_json_constant(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "nan.json"
            p.write_text('{"schema":1,"summary":{"mean_head_tok_s":Infinity},"prompts":{}}', encoding="utf-8")
            row = gap.analyze_file(p)
            assert row is not None
            self.assertFalse(row.exactness_ok)
            self.assertTrue(any("non-finite" in e for e in row.errors))

    def test_checked_in_docs_receipts_nemochonk_and_all_pass_strict(self) -> None:
        receipts_dir = REPO_DIR / "docs" / "receipts"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = gap.main([str(receipts_dir), "--focus", "nemochonk", "--strict", "--format", "json"])
        self.assertEqual(rc, 0, msg=buf.getvalue()[:400])
        payload = json.loads(buf.getvalue())
        self.assertGreaterEqual(payload["receipt_count"], 6)
        self.assertEqual(payload["failure_count"], 0)
        self.assertEqual(payload["uncataloged_count"], 0)
        self.assertTrue(all(r["family"] == "nemochonk" and r["kv_verified"] for r in payload["receipts"]))

        buf_md = io.StringIO()
        with contextlib.redirect_stdout(buf_md):
            rc_all = gap.main([str(receipts_dir), "--strict", "--format", "markdown"])
        self.assertEqual(rc_all, 0)
        md = buf_md.getvalue()
        self.assertIn("| Arch | TP | Mode | Model |", md)
        self.assertIn("NemoChonk-Nano-95B-A7B", md)
        self.assertIn("sm_121", md)
        self.assertIn("sm_120", md)


if __name__ == "__main__":
    unittest.main()
