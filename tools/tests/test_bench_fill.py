"""bench_fill's waits and exactness verdict, without a model."""
import contextlib
import io
import sys
import unittest
import tempfile
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_fill


def receipt(sent, times, sha="a" * 64, cached=0, ttft=None):
    return {"sent": sent, "completed": times[-1] + 0.25, "pieces": [(t, 1) for t in times],
            "ttft_s": times[0] - sent if ttft is None else ttft, "token_sha": sha[:12], "token_sha256": sha,
            "cached_tokens": cached, "complete": True, "error": None, "tokens": len(times),
            "prefill_seconds": 4.0, "time_to_first_token": 4.5, "prefill_widths": [1024, 1024]}


def orders(reply_sha="a" * 64, long_cached=0):
    alone = {"reply": receipt(0.0, [1.0, 2.0]), "long": receipt(0.0, [5.0, 6.0], sha="b" * 64)}
    first = {"reply": receipt(10.0, [10.5, 11.0, 13.0], sha=reply_sha),
             "long": receipt(10.5, [20.5, 21.0], sha="b" * 64, cached=long_cached)}
    second = {"reply": receipt(35.0, [36.0, 37.0]), "long": receipt(30.0, [40.0, 41.0], sha="b" * 64)}
    return alone, first, second


def trace(long_rows=2048, between=True, steady=True):
    events = []

    def add(kind, id_, to, from_=0):
        start = len(events) * 2
        events.append({"t0_ns": start, "t1_ns": start + int(kind == "fill"), "kind": kind, "id": id_, "stream": id_,
                       "rows_from": from_, "rows_to": to, "ok": True})

    for id_, rows in [(1, 10), (2, long_rows), (3, 10), (4, 10), (5, long_rows), (6, long_rows), (7, 10)]:
        add("submit", id_, rows)
    for long_id, reply_id in [(5, 4), (6, 7)]:
        half = long_rows // 2
        add("fill", long_id, half)
        if between:
            add("decode", reply_id, 1)
            if steady:
                add("decode", reply_id, 2, 1)
        add("fill", long_id, long_rows, half)
        if not between:
            add("decode", reply_id, 1)
    return events


class Fill(unittest.TestCase):
    def test_waits(self):
        report = bench_fill.summary(*orders())
        self.assertEqual(report["alone"], {"reply_s": 2.0, "long_ttft_s": 5.0})
        self.assertEqual(report["reply_first"]["long_native_prefill_wall_s"], 4.0)
        self.assertEqual(report["reply_first"]["long_server_ttft_s"], 4.5)
        self.assertEqual(report["reply_first"]["long_wall_s"], 10.75)
        self.assertEqual(report["reply_first"]["long_prefill_widths"], [1024, 1024])
        self.assertEqual(report["mixed_load"], "unknown")
        self.assertEqual(report["reply_first"]["reply_s"], 3.0)
        self.assertEqual(report["reply_first"]["long_ttft_s"], 10.0)
        self.assertEqual(report["reply_first"]["both_done_s"], 11.0)
        self.assertEqual(report["long_first"]["both_done_s"], 11.0)
        self.assertEqual(report["reply_first"]["reply_gap_max_ms"], 2000.0)

    def test_owned_decode_between_fills_proves_both_mixed_orders(self):
        report = bench_fill.summary(*orders(), trace=trace(), long_rows=2048)
        self.assertEqual(report["mixed_load"], "verified_mixed")
        self.assertEqual(report["reply_first"]["native_mix"], "verified_mixed")
        self.assertEqual(report["long_first"]["native_mix"], "verified_mixed")

    def test_serialized_control_cannot_masquerade_as_mixed_load(self):
        report = bench_fill.summary(*orders(), trace=trace(between=False), long_rows=2048)
        self.assertEqual(report["mixed_load"], "verified_serialized")

    def test_first_token_between_fills_does_not_prove_steady_decode(self):
        report = bench_fill.summary(*orders(), trace=trace(steady=False), long_rows=2048)
        self.assertEqual(report["mixed_load"], "verified_first_token_only")

    def test_decode_between_lines_must_have_occurred_between_calls(self):
        events = trace()
        event = next(e for e in events if e["kind"] == "decode" and e["id"] == 4 and e["rows_from"] == 1)
        end = next(e["t1_ns"] for e in events if e["kind"] == "fill" and e["id"] == 5 and e["rows_to"] == 2048)
        event["t0_ns"] = event["t1_ns"] = end + 1
        report = bench_fill.summary(*orders(), trace=events, long_rows=2048)
        self.assertEqual(report["mixed_load"], "verified_first_token_only")
        self.assertEqual(report["reply_first"]["native_mix"], "verified_first_token_only")

    def test_decode_rows_from_different_admissions_are_invalid(self):
        events = trace()
        event = next(e for e in events if e["kind"] == "decode" and e["id"] == 4 and e["rows_from"] == 1)
        event["stream"] += 10
        report = bench_fill.summary(*orders(), trace=events, long_rows=2048)
        self.assertEqual(report["reply_first"]["native_mix"], "invalid")
        self.assertEqual(report["mixed_load"], "invalid")

    def test_owned_work_before_submit_is_invalid(self):
        events = trace()
        submit = next(e for e in events if e["kind"] == "submit" and e["id"] == 4)
        submit["t0_ns"] = submit["t1_ns"] = events[-1]["t1_ns"] + 1
        report = bench_fill.summary(*orders(), trace=events, long_rows=2048)
        self.assertEqual(report["mixed_load"], "invalid")

    def test_short_control_is_not_a_long_mixed_load(self):
        report = bench_fill.summary(*orders(), trace=trace(long_rows=512), long_rows=512)
        self.assertEqual(report["mixed_load"], "not_long")

    def test_legacy_rounds_without_owned_decode_are_unknown(self):
        events = [e for e in trace() if e["kind"] != "decode"]
        events.append({**events[-1], "kind": "round", "id": 0, "stream": 1})
        report = bench_fill.summary(*orders(), trace=events, long_rows=2048)
        self.assertEqual(report["mixed_load"], "unknown")

    def test_exact_and_cold(self):
        report = bench_fill.summary(*orders())
        self.assertTrue(report["exact"])
        self.assertTrue(report["cold"])

    def test_a_different_reply_is_not_exact(self):
        self.assertFalse(bench_fill.summary(*orders(reply_sha="c" * 64))["exact"])

    def test_a_missing_hash_is_not_exact(self):
        alone, first, second = orders()
        first["reply"]["token_sha256"] = None
        self.assertFalse(bench_fill.summary(alone, first, second)["exact"])

    def test_a_cached_long_prompt_is_not_cold(self):
        self.assertFalse(bench_fill.summary(*orders(long_cached=8))["cold"])

    def test_gaps_with_one_piece(self):
        self.assertEqual(bench_fill.largest_gaps([(1.0, 1)]), (None, None))

    def test_partial_trace_json_is_unknown_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "native.jsonl"
            path.write_text('{"t0_ns": 0}\n{"t0_ns":', encoding="utf-8")
            events = bench_fill.read_trace(path, 0)
        self.assertIsNone(events)
        self.assertEqual(bench_fill.summary(*orders(), trace=events, long_rows=2048)["mixed_load"], "unknown")

    def test_row_and_summary_tolerate_empty_pieces_and_missing_ttft(self):
        alone, first, second = orders()
        failed = {"sent": 10.0, "completed": 10.5, "pieces": [], "ttft_s": None, "token_sha": None,
                  "token_sha256": None, "cached_tokens": 0, "complete": False, "error": "timeout", "tokens": 0}
        first["reply"] = failed
        report = bench_fill.summary(alone, first, second)
        self.assertFalse(report["exact"])
        self.assertIsNone(report["reply_first"]["reply_s"])
        self.assertIsNone(report["reply_first"]["reply_gap_max_ms"])

        alone["long"] = failed
        report2 = bench_fill.summary(alone, first, second)
        self.assertIsNone(report2["alone"]["long_ttft_s"])

    def test_cold_rejects_boolean_and_missing_cached_tokens(self):
        alone, first, second = orders()
        first["long"]["cached_tokens"] = False
        self.assertFalse(bench_fill.summary(alone, first, second)["cold"])
        del first["long"]["cached_tokens"]
        self.assertFalse(bench_fill.summary(alone, first, second)["cold"])

    def test_together_propagates_worker_thread_exception(self):
        args = mock.Mock(base="http://127.0.0.1:1", model="m")
        with mock.patch.object(bench_fill, "request", side_effect=RuntimeError("stream failed")):
            with self.assertRaisesRegex(RuntimeError, "stream failed"):
                bench_fill.together(args, None, ({"name": "a"}, 4), ({"name": "b"}, 4), 0.0)

    def test_read_trace_non_utf8_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "native.jsonl"
            path.write_bytes(b"\xff\xfe\x00\n")
            self.assertIsNone(bench_fill.read_trace(path, 0))

    def test_main_rejects_invalid_numeric_flags(self):
        for flag in (["--long", "0"], ["--reply", "0"], ["--lead", "-1"], ["--lead", "nan"], ["--lead", "inf"]):
            argv = ["bench_fill.py", "http://127.0.0.1:1", "m", "--corpus", "missing.txt", *flag]
            with self.subTest(flag=flag), mock.patch.object(sys, "argv", argv), \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    bench_fill.main()
                self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
