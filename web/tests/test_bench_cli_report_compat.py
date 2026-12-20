"""Compatibility tests confirming `tensorfold bench` JSON receipts render in TensorFold Web."""

from __future__ import annotations

import json
import unittest

from tensorfold_web import bench_store


def _bench_cli_receipt(mode: str = "profile", *, drafts_active: bool = True) -> dict:
    """Build a representative `tensorfold-bench-v1` JSON receipt as emitted by `bench_json.zig`."""
    overall = {
        "prompts": 4,
        "tokens": 128,
        "tps": 148.5 if mode != "prefill" else None,
        "tps_paired": 148.5 if drafts_active and mode == "profile" else None,
        "tps_no_drafts": 92.0 if drafts_active and mode == "profile" else None,
        "gain": ((148.5 - 92.0) / 92.0) if drafts_active and mode == "profile" else None,
        "gain_pairs": 1 if drafts_active and mode == "profile" else 0,
        "ttft": 0.042,
        "prefill_s": 0.038,
        "gap_p50": 0.0067,
        "gap_p95": 0.0091,
        "acceptance": 0.75 if drafts_active else None,
        "checked": 2 if mode == "profile" else 0,
        "exact": 2 if mode == "profile" else 0,
        "errors": 0,
    }
    return {
        "schema_version": 1,
        "kind": "tensorfold-bench-v1",
        "tensorfold_version": "1.4.7",
        "suite": "standard" if mode == "profile" else ("prefill" if mode == "prefill" else "concurrency"),
        "suite_sha256": "a" * 64,
        "seed": 20261220,
        "command": "tensorfold bench --url http://127.0.0.1:8080 --model TensorFold/Demo-7B --suite standard",
        "target": {
            "url": "http://127.0.0.1:8080",
            "model": "TensorFold/Demo-7B",
            "version": "1.4.7",
            "backend": "cuda",
            "device": "Example GPU",
            "max_batch_size": 16,
            "peak_memory_bytes": 8 * 1024 ** 3,
            "active_memory_bytes": 6 * 1024 ** 3,
            "memory_limit_bytes": 24 * 1024 ** 3,
            "revision": "0123456789abcdef0123456789abcdef01234567",
            "config_sha256": "b" * 64,
            "tokenizer_sha256": "c" * 64,
            "quantization": "bf16",
            "cpu_model": "Example CPU",
            "gpu_name": "Example GPU",
            "gpu_count": 1,
            "system_memory_bytes": 64 * 1024 ** 3,
            "health_ok": True,
        },
        "compare_url": None,
        "settings": {"max_tokens": 128, "timeout_s": 120, "seed": 20261220},
        "prefill": [
            {
                "name": "pp512",
                "target_prompt_tokens": 512,
                "prompt_tokens": 512,
                "cached_tokens": 0,
                "uncached_prompt_tokens": 512,
                "ttft_ms": 42.0,
                "prefill_ms": 38.0,
                "prefill_tok_s": 13473.68,
                "timing_source": "server",
                "token_sha256": "d" * 64,
                "ok": True,
                "error": None,
            },
            {
                "name": "pp2048",
                "target_prompt_tokens": 2048,
                "prompt_tokens": 2048,
                "cached_tokens": 0,
                "uncached_prompt_tokens": 2048,
                "ttft_ms": 140.0,
                "prefill_ms": 132.0,
                "prefill_tok_s": 15515.15,
                "timing_source": "server",
                "token_sha256": "e" * 64,
                "ok": True,
                "error": None,
            },
        ],
        "decode": {
            "name": "tg128",
            "prompt_tokens": 64,
            "completion_tokens": 128,
            "ttft_ms": 42.0,
            "decode_ms": 855.0,
            "decode_tok_s": 148.5,
            "server_decode_tok_s": 149.2,
            "itl_p50_ms": 6.7,
            "itl_p95_ms": 9.1,
            "itl_mean_ms": 6.8,
            "token_sha256": "f" * 64,
            "content_sha256": "1" * 64,
            "token_evidence": "token_ids",
            "drafts_enabled": drafts_active,
            "spec_rounds": 32 if drafts_active else 0,
            "spec_drafted": 128 if drafts_active else 0,
            "spec_accepted": 96 if drafts_active else 0,
            "ok": True,
            "error": None,
        },
        "concurrency": [
            {
                "concurrency": 1,
                "requests_total": 1,
                "requests_ok": 1,
                "requests_failed": 0,
                "retries": 0,
                "wall_ms": 900.0,
                "total_completion_tokens": 128,
                "aggregate_tok_s": 142.2,
                "per_stream_tok_s": 148.5,
                "ttft_p50_ms": 42.0,
                "ttft_p95_ms": 42.0,
                "e2e_p50_ms": 900.0,
                "e2e_p95_ms": 900.0,
                "first_error": None,
            },
            {
                "concurrency": 4,
                "requests_total": 4,
                "requests_ok": 4,
                "requests_failed": 0,
                "retries": 0,
                "wall_ms": 1100.0,
                "total_completion_tokens": 512,
                "aggregate_tok_s": 465.45,
                "per_stream_tok_s": 116.4,
                "ttft_p50_ms": 68.0,
                "ttft_p95_ms": 85.0,
                "e2e_p50_ms": 1050.0,
                "e2e_p95_ms": 1100.0,
                "first_error": None,
            },
        ],
        "cache": {
            "prompt_tokens_cold": 1024,
            "prompt_tokens_warm": 1024,
            "cached_tokens": 960,
            "cache_hit_ratio": 0.9375,
            "cold_ttft_ms": 95.0,
            "warm_ttft_ms": 18.0,
            "ttft_speedup": 5.2778,
            "cold_token_sha256": "2" * 64,
            "warm_token_sha256": "2" * 64,
            "token_parity": True,
            "used_cache_salt": True,
            "ok": True,
            "error": None,
        },
        "exactness": {
            "exact": True,
            "checks_total": 2,
            "checks_passed": 2,
            "checks_failed": 0,
            "token_sha256": "f" * 64,
            "checks": [
                {
                    "name": "repeat_parity",
                    "passed": True,
                    "status": "pass",
                    "token_count": 64,
                    "baseline_sha256": "f" * 64,
                    "candidate_sha256": "f" * 64,
                    "baseline_tok_s": None,
                    "candidate_tok_s": None,
                    "speedup": None,
                    "drafts_active": None,
                    "detail": None,
                },
                {
                    "name": "draft_vs_plain_parity",
                    "passed": True,
                    "status": "pass" if drafts_active else "pass_drafts_disabled",
                    "token_count": 64,
                    "baseline_sha256": "f" * 64,
                    "candidate_sha256": "f" * 64,
                    "baseline_tok_s": 92.0,
                    "candidate_tok_s": 148.5 if drafts_active else 92.0,
                    "speedup": (148.5 / 92.0) if drafts_active else None,
                    "drafts_active": drafts_active,
                    "detail": None,
                },
            ],
        },
        "errors": 0,
        "token_sha256": "f" * 64,
        "exact": True,
        "verdict": "PASS",
        "id": "bench-1797780000-a1b2c3d4",
        "created": 1797780000,
        "finished": 1797780015,
        "mode": mode,
        "status": "done",
        "model": "TensorFold/Demo-7B",
        "engine": "TensorFold 1.4.7",
        "studio": "tensorfold-bench/1",
        "max_concurrency": 4,
        "protocol": {
            "temperature": 0.0,
            "top_p": 1.0,
            "warmup_tokens": 0,
            "thinking": "off (enable_thinking=false)",
            "output_format": "plain text",
        },
        "machine": {
            "chip": "Example GPU",
            "backend": "cuda",
            "ram_bytes": 64 * 1024 ** 3,
            "tensorfold_version": "1.4.7",
        },
        "hardware": None,
        "memory": {
            "engine_peak_bytes": 8 * 1024 ** 3,
            "system_peak_bytes": 64 * 1024 ** 3,
            "samples": 1,
        },
        "summary": {
            "overall": overall,
            "suites": {"decode": overall},
            "sweep": [
                {
                    "size": 512,
                    "prompt_tokens": 512,
                    "cached": 0,
                    "prefill_s": 0.038,
                    "ttft": 0.042,
                    "prefill_tps": 13473.68,
                    "error": None,
                },
                {
                    "size": 2048,
                    "prompt_tokens": 2048,
                    "cached": 0,
                    "prefill_s": 0.132,
                    "ttft": 0.140,
                    "prefill_tps": 15515.15,
                    "error": None,
                },
            ],
            "load": [
                {
                    "concurrency": 1,
                    "requests": 1,
                    "errors": 0,
                    "total_tps": 142.2,
                    "per_request_tps": 148.5,
                    "ttft_p50": 0.042,
                    "ttft_p95": 0.042,
                },
                {
                    "concurrency": 4,
                    "requests": 4,
                    "errors": 0,
                    "total_tps": 465.45,
                    "per_request_tps": 116.4,
                    "ttft_p50": 0.068,
                    "ttft_p95": 0.085,
                },
            ],
        },
        "results": [
            {
                "suite": "decode",
                "prompt": "tg128",
                "draft": True,
                "error": None,
                "text": "",
                "same": None,
                "compared_by": None,
                "m": {
                    "tokens": 128,
                    "tps": 148.5,
                    "ttft": 0.042,
                    "prefill_s": None,
                    "gap_p50": 0.0067,
                    "gap_p95": 0.0091,
                    "sha": "f" * 64,
                    "runtime": {"drafts": drafts_active, "drafted": 128 if drafts_active else 0, "accepted": 96 if drafts_active else 0},
                },
            },
            {
                "suite": "prefill",
                "prompt": "pp512",
                "draft": True,
                "error": None,
                "text": "",
                "m": {
                    "tokens": None,
                    "tps": None,
                    "ttft": 0.042,
                    "prefill_s": 0.038,
                    "gap_p50": None,
                    "gap_p95": None,
                    "runtime": {},
                },
            },
        ],
        "notes": ["reproduce: tensorfold bench --url http://127.0.0.1:8080 --model TensorFold/Demo-7B --suite standard"],
    }


class BenchCliReportCompatibility(unittest.TestCase):
    def test_bench_cli_receipt_validates_and_renders_in_web_report(self):
        from tensorfold_web import report

        for mode in ("profile", "prefill", "load"):
            doc = _bench_cli_receipt(mode)
            loaded = bench_store._run(json.dumps(doc))
            self.assertEqual(loaded["kind"], "tensorfold-bench-v1")
            for row in doc["results"]:
                bench_store._result(json.dumps(row))
            found = report.findings(doc)
            self.assertIsInstance(found, list)
            text = report.share_text(doc)
            self.assertIn("TensorFold/Demo-7B", text)
            page = report.html_report(doc)
            self.assertTrue(page.startswith("<!doctype html>"))
            self.assertIn('<script type="application/json" id="receipt">', page)
            if mode == "prefill":
                self.assertIn('aria-label="Prefill speed by prompt size"', page)
            elif mode == "load":
                self.assertIn('aria-label="Speed by requests at once"', page)
            else:
                self.assertIn("Without drafts", page)
                self.assertIn("8.0 GB", page)


    def test_bench_cli_receipt_with_drafts_disabled_suppresses_web_speedup(self):
        from tensorfold_web import report

        doc = _bench_cli_receipt("profile", drafts_active=False)
        bench_store._run(json.dumps(doc))
        page = report.html_report(doc)
        self.assertNotIn("Without drafts", page)
        self.assertNotIn("<dt>Gain</dt>", page)

    def test_decode_row_is_uncompared_and_accepts_unavailable_timing(self):
        doc = _bench_cli_receipt()
        row = doc["results"][0]
        self.assertIsNone(row["same"])
        self.assertIsNone(row["compared_by"])
        for key in ("tps", "gap_p50", "gap_p95"):
            row["m"][key] = None
        bench_store._run(json.dumps(doc))
        bench_store._result(json.dumps(row))


if __name__ == "__main__":
    unittest.main()
