import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "recall_short"))
import evaluate


class FakeStream(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


def sse_bytes(events):
    lines = []
    for ev in events:
        if ev == "[DONE]":
            lines.append(b"data: [DONE]\n")
        else:
            lines.append(b"data: " + json.dumps(ev).encode("utf-8") + b"\n")
    return b"".join(lines)


class RecallShortGuardTests(unittest.TestCase):
    def setUp(self):
        self.case = {"id": "c1", "split": "related", "family": "validator", "prompt": "hi"}

    def test_stream_case_handles_null_choices_and_zero_wall_span(self):
        raw = sse_bytes([
            {"choices": None, "usage": None},
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 4, "completion_tokens": 2},
             "tensorfold": {"token_ids": [10, 11], "seconds": 0.5}},
            "[DONE]",
        ])
        with patch.object(evaluate.urllib.request, "urlopen", return_value=FakeStream(raw)), patch.object(
            evaluate.time, "perf_counter", return_value=10.0
        ):
            row = evaluate.stream_case("http://127.0.0.1:8080", "m", self.case, 16)
        self.assertEqual(row["tokens"], 2)
        self.assertIsNone(row["end_to_end_tps"])

    def test_stream_case_rejects_bool_seconds_and_bad_token_ids_and_non_dict_chunks(self):
        bad_payloads = [
            sse_bytes([["not", "a", "dict"], "[DONE]"]),
            sse_bytes([
                {"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}],
                 "usage": {"completion_tokens": True},
                 "tensorfold": {"token_ids": [1], "seconds": 0.5}},
                "[DONE]",
            ]),
            sse_bytes([
                {"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}],
                 "usage": {"completion_tokens": 1},
                 "tensorfold": {"token_ids": [1], "seconds": True}},
                "[DONE]",
            ]),
            sse_bytes([
                {"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}],
                 "usage": {"completion_tokens": 1},
                 "tensorfold": {"token_ids": [True], "seconds": 0.5}},
                "[DONE]",
            ]),
            sse_bytes([
                {"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}],
                 "usage": {"completion_tokens": 1},
                 "tensorfold": {"token_ids": [-1], "seconds": 0.5}},
                "[DONE]",
            ]),
            sse_bytes([
                {"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}],
                 "usage": {"completion_tokens": 1},
                 "tensorfold": {"token_ids": [1], "seconds": 0.5},
                 "speculative": {"proposer": "bad"}},
                "[DONE]",
            ]),
        ]
        for idx, payload in enumerate(bad_payloads):
            with self.subTest(idx=idx), patch.object(
                evaluate.urllib.request, "urlopen", return_value=FakeStream(payload)
            ), self.assertRaises(ValueError):
                evaluate.stream_case("http://127.0.0.1:8080", "m", self.case, 16)

    def test_short_delta_rejects_malformed_and_bool_counters(self):
        good = {"short": {"proposals": 1, "proposed": 2, "accepted": 1}}
        for before, after in (
            (None, good),
            ({"short": None}, good),
            ({"short": {"proposals": False, "proposed": 0, "accepted": 0}},
             {"short": {"proposals": True, "proposed": 1, "accepted": 0}}),
            ({"short": {"proposals": 0}}, good),
        ):
            with self.subTest(before=before, after=after), self.assertRaises(ValueError):
                evaluate.short_delta(before, after)

    def test_compare_rejects_empty_nan_and_zero_time_without_crashing(self):
        with self.assertRaises(ValueError):
            evaluate.compare([])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "nan.json"
            p.write_text('{"workload_sha256": "x", "model": "m", "mode": "measure", "val": NaN}', encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate.compare([p])

            workload_raw = evaluate.WORKLOAD.read_bytes()
            workload_sha = evaluate.hashlib.sha256(workload_raw).hexdigest()
            eval_cases = [c for c in json.loads(workload_raw)["cases"] if c["split"] != "train"]
            paths = []
            for arm in evaluate.ARMS:
                rows = []
                for c in eval_cases:
                    row = {
                        "id": c["id"], "split": c["split"], "family": c["family"],
                        "tokens": 4, "token_ids": [1, 2, 3, 4], "finish": "stop",
                        "decode_seconds": 0.0, "delivery_seconds": 0.0, "end_to_end_seconds": 0.0,
                        "recall": None,
                    }
                    if arm == "short-recall":
                        row["short_recall"] = {"proposals": 1, "proposed": 2, "accepted": 1}
                    rows.append(row)
                before = {"state": "off"} if arm == "default" else {"state": "read-only", "ids": 10, "tokenizer": "t"}
                report = {
                    "mode": "measure", "arm": arm, "block": 0, "model": "m",
                    "workload_sha256": workload_sha, "before": before, "rows": rows,
                }
                rp = Path(tmp) / f"{arm}.json"
                rp.write_text(json.dumps(report), encoding="utf-8")
                paths.append(rp)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                evaluate.compare(paths)
            out = json.loads(buf.getvalue())
            self.assertIsNone(out["results"]["related"]["default"]["block_tps"][0]["decode"])

    def test_oversized_integer_timings_do_not_overflow_stream_or_compare(self):
        huge = 10 ** 400
        payload = sse_bytes([
            {"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}],
             "usage": {"completion_tokens": 1},
             "tensorfold": {"token_ids": [1], "seconds": huge}},
            "[DONE]",
        ])
        with patch.object(evaluate.urllib.request, "urlopen", return_value=FakeStream(payload)):
            with self.assertRaises(ValueError):
                evaluate.stream_case("http://127.0.0.1:8080", "m", self.case, 16)

        with tempfile.TemporaryDirectory() as tmp:
            workload_raw = evaluate.WORKLOAD.read_bytes()
            workload_sha = evaluate.hashlib.sha256(workload_raw).hexdigest()
            eval_cases = [c for c in json.loads(workload_raw)["cases"] if c["split"] != "train"]
            paths = []
            for arm in evaluate.ARMS:
                rows = []
                for idx, c in enumerate(eval_cases):
                    decode_s = huge if (arm == "default" and idx == 0) else 10 ** 308 if arm == "stock-recall" else 1.0
                    row = {
                        "id": c["id"], "split": c["split"], "family": c["family"],
                        "tokens": 4, "token_ids": [1, 2, 3, 4], "finish": "stop",
                        "decode_seconds": decode_s, "delivery_seconds": 1.0, "end_to_end_seconds": 1.0,
                        "recall": None,
                    }
                    if arm == "short-recall":
                        row["short_recall"] = {"proposals": 1, "proposed": 2, "accepted": 1}
                    rows.append(row)
                before = {"state": "off"} if arm == "default" else {"state": "read-only", "ids": 10, "tokenizer": "t"}
                report = {
                    "mode": "measure", "arm": arm, "block": 0, "model": "m",
                    "workload_sha256": workload_sha, "before": before, "rows": rows,
                }
                rp = Path(tmp) / f"{arm}.json"
                rp.write_text(json.dumps(report), encoding="utf-8")
                paths.append(rp)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                evaluate.compare(paths)
            out = json.loads(buf.getvalue())
            self.assertIsNone(out["results"]["related"]["default"]["block_tps"][0]["decode"])
            self.assertIsNone(out["results"]["related"]["stock-recall"]["block_tps"][0]["decode"])
            self.assertAlmostEqual(out["results"]["related"]["short-recall"]["block_tps"][0]["decode"], 3.0)

    def test_mixed_int_float_timing_sum_overflow_marks_rate_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            workload_raw = evaluate.WORKLOAD.read_bytes()
            workload_sha = evaluate.hashlib.sha256(workload_raw).hexdigest()
            eval_cases = [c for c in json.loads(workload_raw)["cases"] if c["split"] != "train"]
            paths = []
            for arm in evaluate.ARMS:
                rows = []
                related_idx = 0
                for c in eval_cases:
                    decode_s = 1.0
                    if arm == "default" and c["split"] == "related":
                        decode_s = 10 ** 308 if related_idx < 2 else 1.0
                        related_idx += 1
                    row = {
                        "id": c["id"], "split": c["split"], "family": c["family"],
                        "tokens": 4, "token_ids": [1, 2, 3, 4], "finish": "stop",
                        "decode_seconds": decode_s, "delivery_seconds": 1.0, "end_to_end_seconds": 1.0,
                        "recall": None,
                    }
                    if arm == "short-recall":
                        row["short_recall"] = {"proposals": 1, "proposed": 2, "accepted": 1}
                    rows.append(row)
                before = {"state": "off"} if arm == "default" else {"state": "read-only", "ids": 10, "tokenizer": "t"}
                report = {
                    "mode": "measure", "arm": arm, "block": 0, "model": "m",
                    "workload_sha256": workload_sha, "before": before, "rows": rows,
                }
                rp = Path(tmp) / f"{arm}.json"
                rp.write_text(json.dumps(report), encoding="utf-8")
                paths.append(rp)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                evaluate.compare(paths)
            out = json.loads(buf.getvalue())
            self.assertIsNone(out["results"]["related"]["default"]["block_tps"][0]["decode"])
            self.assertEqual(out["results"]["related"]["decode_ratio_vs_default"]["block_ratios"], [])
            self.assertIsNone(out["results"]["related"]["decode_ratio_vs_default"]["median"])
            self.assertAlmostEqual(out["results"]["related"]["short-recall"]["block_tps"][0]["decode"], 3.0)

    def test_even_block_large_finite_ratio_median_stays_finite_for_strict_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            workload_raw = evaluate.WORKLOAD.read_bytes()
            workload_sha = evaluate.hashlib.sha256(workload_raw).hexdigest()
            eval_cases = [c for c in json.loads(workload_raw)["cases"] if c["split"] != "train"]
            paths = []
            for block in (0, 1):
                for arm in evaluate.ARMS:
                    rows = []
                    for c in eval_cases:
                        decode_s = 0.1 if arm == "short-recall" else 1e307
                        row = {
                            "id": c["id"], "split": c["split"], "family": c["family"],
                            "tokens": 4, "token_ids": [1, 2, 3, 4], "finish": "stop",
                            "decode_seconds": decode_s, "delivery_seconds": 1.0, "end_to_end_seconds": 1.0,
                            "recall": None,
                        }
                        if arm == "short-recall":
                            row["short_recall"] = {"proposals": 1, "proposed": 2, "accepted": 1}
                        rows.append(row)
                    before = {"state": "off"} if arm == "default" else {"state": "read-only", "ids": 10, "tokenizer": "t"}
                    report = {
                        "mode": "measure", "arm": arm, "block": block, "model": "m",
                        "workload_sha256": workload_sha, "before": before, "rows": rows,
                    }
                    rp = Path(tmp) / f"b{block}-{arm}.json"
                    rp.write_text(json.dumps(report), encoding="utf-8")
                    paths.append(rp)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                evaluate.compare(paths)
            def reject_nonfinite(token):
                raise ValueError(f"nonfinite JSON constant: {token}")

            out = json.loads(buf.getvalue(), parse_constant=reject_nonfinite)
            ratio_info = out["results"]["related"]["decode_ratio_vs_default"]
            self.assertEqual(len(ratio_info["block_ratios"]), 2)
            self.assertTrue(math.isfinite(ratio_info["median"]) and ratio_info["median"] > 0)
            self.assertAlmostEqual(ratio_info["median"], 1e308)

    def test_run_rejects_boolean_ids_in_recall_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "out.json"
            seed_args = SimpleNamespace(command="seed", arm=None, block=None, base="http://127.0.0.1:8080", model="m", out=out_path)
            with patch.object(evaluate, "record_state", return_value={"state": "on", "ids": False}), patch.object(
                evaluate, "stream_case", side_effect=AssertionError("stream_case must not run")
            ):
                with self.assertRaises(ValueError):
                    evaluate.run(seed_args)
            meas_args = SimpleNamespace(command="measure", arm="stock-recall", block=0, base="http://127.0.0.1:8080", model="m", out=out_path)
            with patch.object(evaluate, "record_state", return_value={"state": "read-only", "ids": True}), patch.object(
                evaluate, "stream_case", side_effect=AssertionError("stream_case must not run")
            ):
                with self.assertRaises(ValueError):
                    evaluate.run(meas_args)


if __name__ == "__main__":
    unittest.main()
