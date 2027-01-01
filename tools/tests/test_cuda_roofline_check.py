#!/usr/bin/env python3
"""Unit tests for tools/cuda_roofline_check.py."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import cuda_roofline_check as roofline  # pylint: disable=wrong-order-import


def _make_receipt(
    *,
    chip: str = "gb10",
    checkpoint_id: str = "RadixArk/Qwen4-35B-A3B-NVFP4@abc",
    world_size: int = 1,
    draft: bool = False,
    mean_head_tok_s: float = 49.0,
    mean_base_tok_s: float = 45.0,
    tamper_exactness: bool = False,
    mismatch_prompt_hash: bool = False,
    fail_draft_check: bool = False,
    fail_control: bool = False,
) -> dict:
    h_p1 = "a" * 64
    h_p2 = "b" * 64
    h_alt = "c" * 64
    prompts = {
        "p1": {
            "base": {"tokens": 128, "complete": True, "token_sha256": h_p1, "tok_s": mean_base_tok_s},
            "head": {
                "tokens": 128,
                "complete": True,
                "token_sha256": ("f" * 64) if mismatch_prompt_hash else h_p1,
                "tok_s": mean_head_tok_s,
            },
            "token_equal": not mismatch_prompt_hash,
        },
        "p2": {
            "base": {"tokens": 128, "complete": True, "token_sha256": h_p2, "tok_s": mean_base_tok_s},
            "head": {"tokens": 128, "complete": True, "token_sha256": h_p2, "tok_s": mean_head_tok_s},
            "token_equal": True,
        },
    }
    draft_check = None
    if draft:
        draft_check = {
            "prompt_id": "p1",
            "plain_token_sha256": h_p1,
            "draft_token_sha256": ("d" * 64) if fail_draft_check else h_p1,
            "equal": not fail_draft_check,
        }
    rec = {
        "schema": 1,
        "pack_id": "tf-receipt-v1",
        "claim": "Unit test synthetic receipt",
        "environment": {
            "chip": chip,
            "os": "linux",
            "arch": "aarch64" if chip == "gb10" else "x86_64",
            "checkpoint_id": checkpoint_id,
            "world_size": world_size,
            "draft": draft,
        },
        "control": {
            "prompt_id": "p1",
            "base_token_sha256": h_p1,
            "alt_token_sha256": h_p1 if fail_control else h_alt,
            "diverged": not fail_control,
        },
        "draft_check": draft_check,
        "summary": {
            "mean_base_tok_s": mean_base_tok_s,
            "mean_head_tok_s": mean_head_tok_s,
            "gain_pct": 8.889,
            "base_noise_pct": 0.1,
        },
        "prompts": prompts,
        "exactness_sha256": ("0" * 64) if tamper_exactness else roofline.exactness_digest(prompts),
    }
    rec["receipt_sha256"] = roofline.receipt_digest(rec)
    return rec


class CudaRooflineCheckTests(unittest.TestCase):
    def test_sm121_single_gpu_roofline_math(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "perf-receipt.json"
            p.write_text(json.dumps(_make_receipt(
                chip="gb10",
                checkpoint_id="RadixArk/Qwen4-35B-A3B-NVFP4@test",
                world_size=1,
                mean_head_tok_s=54.6,
            )), encoding="utf-8")
            res = roofline.analyze_receipt(p, active_bytes_override_gb=2.5)
            assert res is not None
            self.assertTrue(res.exactness_ok)
            self.assertEqual(res.arch, "sm_121")
            self.assertEqual(res.chip_bw_gbs, 273.0)
            self.assertEqual(res.effective_bw_gbs, 273.0)
            self.assertAlmostEqual(res.plain_roofline_tok_s, 109.2, places=3)
            self.assertAlmostEqual(res.achieved_bw_gbs, 136.5, places=3)
            self.assertAlmostEqual(res.utilization_pct, 50.0, places=2)
            self.assertAlmostEqual(res.remaining_gap_tok_s, 54.6, places=3)
            self.assertAlmostEqual(res.remaining_gap_pct, 50.0, places=2)

    def test_sm121_tp2_scales_bandwidth(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "perf-receipt.json"
            p.write_text(json.dumps(_make_receipt(
                chip="gb10",
                checkpoint_id="Bizuayeu/GLM-5.3-Flash-XSFP4@test",
                world_size=2,
                mean_head_tok_s=27.3,
            )), encoding="utf-8")
            res = roofline.analyze_receipt(p, active_bytes_override_gb=18.0)
            assert res is not None
            self.assertTrue(res.exactness_ok)
            self.assertEqual(res.effective_bw_gbs, 546.0)
            self.assertAlmostEqual(res.plain_roofline_tok_s, 30.333, places=3)
            self.assertAlmostEqual(res.utilization_pct, 90.0, places=2)
            self.assertAlmostEqual(res.remaining_gap_pct, 10.0, places=2)

    def test_sm120_blackwell_1792_roofline_math(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "perf-receipt.json"
            p.write_text(json.dumps(_make_receipt(
                chip="rtx-5090",
                checkpoint_id="mistralai/NemoChonk-Nano-95B-A7B-Preview",
                world_size=1,
                mean_head_tok_s=149.333,
            )), encoding="utf-8")
            res = roofline.analyze_receipt(p, active_bytes_override_gb=6.0)
            assert res is not None
            self.assertTrue(res.exactness_ok)
            self.assertEqual(res.arch, "sm_120")
            self.assertEqual(res.chip_bw_gbs, 1792.0)
            self.assertAlmostEqual(res.plain_roofline_tok_s, 298.667, places=3)
            self.assertAlmostEqual(res.utilization_pct, 50.0, places=1)

    def test_rejects_tampered_exactness_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "perf-receipt.json"
            p.write_text(json.dumps(_make_receipt(tamper_exactness=True)), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = roofline.main([str(p), "--format", "json"])
            self.assertEqual(rc, 1)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["exactness_failures"], 1)
            self.assertIn("exactness_sha256 mismatch", payload["receipts"][0]["exactness_errors"][0])

    def test_rejects_prompt_hash_mismatch_and_failed_draft_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "mismatch.json"
            p1.write_text(json.dumps(_make_receipt(mismatch_prompt_hash=True)), encoding="utf-8")
            r1 = roofline.analyze_receipt(p1)
            assert r1 is not None
            self.assertFalse(r1.exactness_ok)
            self.assertTrue(any("base/head token_sha256 mismatch" in e for e in r1.exactness_errors))

            p2 = Path(td) / "draft-fail.json"
            p2.write_text(json.dumps(_make_receipt(draft=True, fail_draft_check=True)), encoding="utf-8")
            r2 = roofline.analyze_receipt(p2)
            assert r2 is not None
            self.assertFalse(r2.exactness_ok)
            self.assertTrue(any("draft_check failed" in e for e in r2.exactness_errors))

    def test_rejects_nan_json_constant(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "nan-receipt.json"
            p.write_text('{"schema":1,"summary":{"mean_head_tok_s":NaN},"prompts":{}}', encoding="utf-8")
            res = roofline.analyze_receipt(p)
            assert res is not None
            self.assertFalse(res.exactness_ok)
            self.assertTrue(any("non-finite JSON constant" in e for e in res.exactness_errors))

    def test_real_checked_in_docs_receipts_pass_strict(self) -> None:
        receipts_dir = REPO_ROOT / "docs" / "receipts"
        self.assertTrue(receipts_dir.is_dir())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = roofline.main([str(receipts_dir), "--strict", "--format", "json"])
        self.assertEqual(rc, 0, msg=buf.getvalue()[:500])
        payload = json.loads(buf.getvalue())
        self.assertGreaterEqual(payload["receipt_count"], 40)
        self.assertEqual(payload["exactness_failures"], 0)
        self.assertEqual(payload["uncataloged_count"], 0)
        arches = {r["arch"] for r in payload["receipts"]}
        self.assertEqual(arches, {"sm_120", "sm_121"})
        pro5000 = [r for r in payload["receipts"] if "pro 5000" in r["chip"].lower() or "pro-5000" in r["chip"].lower()]
        self.assertTrue(pro5000)
        self.assertTrue(all(r["chip_bw_gbs"] == 1344.0 for r in pro5000))
        pro6000 = [r for r in payload["receipts"] if "pro-6000" in r["chip"].lower()]
        self.assertTrue(pro6000)
        self.assertTrue(all(r["chip_bw_gbs"] == 1792.0 for r in pro6000))

    def test_sm120_chip_bandwidth_tiers_pro5000_vs_pro6000(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p5 = Path(td) / "pro5000.json"
            p6 = Path(td) / "pro6000.json"
            pm = Path(td) / "mobile5090.json"
            p5.write_text(json.dumps(_make_receipt(
                chip="NVIDIA RTX PRO 5000 72GB Blackwell",
                checkpoint_id="mistralai/NemoChonk-Nano-95B-A7B-Preview",
                world_size=1,
                mean_head_tok_s=112.0,
            )), encoding="utf-8")
            p6.write_text(json.dumps(_make_receipt(
                chip="rtx-pro-6000-blackwell-maxq",
                checkpoint_id="mistralai/NemoChonk-Nano-95B-A7B-Preview",
                world_size=1,
                mean_head_tok_s=149.333,
            )), encoding="utf-8")
            pm.write_text(json.dumps(_make_receipt(
                chip="rtx-5090-laptop",
                checkpoint_id="mistralai/NemoChonk-Nano-95B-A7B-Preview",
                world_size=1,
                mean_head_tok_s=74.667,
            )), encoding="utf-8")
            r5 = roofline.analyze_receipt(p5)
            r6 = roofline.analyze_receipt(p6)
            rm = roofline.analyze_receipt(pm)
            assert r5 is not None and r6 is not None and rm is not None
            self.assertEqual(r5.chip_bw_gbs, 1344.0)
            self.assertAlmostEqual(r5.plain_roofline_tok_s, 224.0, places=3)
            self.assertAlmostEqual(r5.utilization_pct, 50.0, places=1)
            self.assertEqual(r6.chip_bw_gbs, 1792.0)
            self.assertAlmostEqual(r6.plain_roofline_tok_s, 298.667, places=3)
            self.assertEqual(rm.chip_bw_gbs, 896.0)
            summary = roofline.summarize_best([r5, r6, rm])
            self.assertEqual([s["chip_bw_gbs"] for s in summary], [896.0, 1344.0, 1792.0])

    def test_markdown_and_plain_only_filters(self) -> None:
        receipts_dir = REPO_ROOT / "docs" / "receipts"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = roofline.main([str(receipts_dir), "--arch", "sm_121", "--plain-only", "--format", "markdown"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("| Arch | TP | Mode |", out)
        self.assertIn("| sm_121 |", out)
        self.assertNotIn("| sm_120 |", out)
        self.assertNotIn("draft/", out)


if __name__ == "__main__":
    unittest.main()
