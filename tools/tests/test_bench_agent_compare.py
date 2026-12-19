"""Focused overflow and strict type tests for tools/bench_agent_compare.py."""
import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_agent_compare as compare
import bench_cache_agents as cli
from bench_agent_trace import digest, request_schedule


def _report(ttft=0.25, tokens=2, cached=0):
    settings = {
        "trace": "agent_loops",
        "conversations": 1,
        "rounds": 1,
        "prefix_tokens": 1,
        "reply_tokens": 2,
        "seed": 7,
        "temperature": 0,
        "one_offs_per_turn": 2,
        "history_mode": "measured_replies",
    }
    rows = []
    for index, identity in enumerate(request_schedule(settings)):
        rows.append({
            "index": index,
            "trace": "agent_loops",
            **identity,
            "request_seed": 7 + index,
            "request_sha256": f"{index + 1:064x}",
            "complete": True,
            "error": None,
            "prompt_tokens": 10,
            "cached_tokens": cached,
            "cache_state": "cold" if cached == 0 else "reused",
            "tokens": tokens,
            "ttft_s": ttft,
            "output_sha256": "a" * 64,
            "token_sha256": "b" * 64,
        })
    return {
        "schema_version": 1,
        "benchmark": "cache_agents",
        "settings": settings,
        "expected_requests": len(rows),
        "completed_schedule": True,
        "thinking": {"thinking": "off", "enabled": False},
        "system_prefixes": [{"tokens": 1, "text_sha256": "c" * 64, "ids_sha256": "d" * 64}],
        "fixture_sha256": digest([r["request_sha256"] for r in rows]),
        "rows": rows,
    }


class AgentCompareGuardTests(unittest.TestCase):
    def test_valid_pair_qualifies_with_exact_deltas(self):
        left = _report(ttft=0.5, cached=0)
        right = _report(ttft=0.25, cached=4)
        got = compare.compare(left, right)
        self.assertTrue(got["qualified"])
        self.assertTrue(got["token_exact"])
        trace = got["traces"]["agent_loops"]
        self.assertEqual(trace["rebuilt_rows_b_minus_a"], -12)
        self.assertAlmostEqual(trace["a"]["ttft_sum_s"], 1.5)
        self.assertAlmostEqual(trace["b"]["ttft_sum_s"], 0.75)
        self.assertAlmostEqual(trace["ttft_sum_b_minus_a_s"], -0.75)

    def test_ttft_sum_overflow_does_not_emit_inf_nan_or_raise(self):
        for big in (1e308, 10**308):
            with self.subTest(big=big):
                left = _report(ttft=big)
                right = _report(ttft=big)
                summary = compare.summarize(left["rows"])
                self.assertIsNone(summary["ttft_sum_s"])
                got = compare.compare(left, right)
                trace = got["traces"]["agent_loops"]
                self.assertIsNone(trace["a"]["ttft_sum_s"])
                self.assertIsNone(trace["b"]["ttft_sum_s"])
                self.assertIsNone(trace["ttft_sum_b_minus_a_s"])
        mixed_left = _report(ttft=10**308)
        mixed_left["rows"][2]["ttft_s"] = 0.5
        mixed_right = _report(ttft=0.5)
        self.assertIsNone(compare.summarize(mixed_left["rows"])["ttft_sum_s"])
        got = compare.compare(mixed_left, mixed_right)
        trace = got["traces"]["agent_loops"]
        self.assertIsNone(trace["a"]["ttft_sum_s"])
        self.assertTrue(math.isfinite(trace["b"]["ttft_sum_s"]))
        self.assertIsNone(trace["ttft_sum_b_minus_a_s"])

    def test_validate_rejects_float_and_bool_integer_fields(self):
        cases = [
            ("one_offs_per_turn", lambda r: r["settings"].__setitem__("one_offs_per_turn", 2.0), "invalid_settings"),
            ("expected_requests", lambda r: r.__setitem__("expected_requests", 3.0), "invalid_schedule"),
            ("prefix_bool", lambda r: r["system_prefixes"][0].__setitem__("tokens", True), "invalid_fixture_evidence"),
            ("prefix_float", lambda r: r["system_prefixes"][0].__setitem__("tokens", 1.0), "invalid_fixture_evidence"),
        ]
        for label, mutate, pattern in cases:
            with self.subTest(case=label):
                bad = _report()
                mutate(bad)
                with self.assertRaisesRegex(ValueError, f"^{pattern}$"):
                    compare.validate(bad)

    def test_compare_rejects_bool_tokens_and_bool_int_metadata_confusion(self):
        left = _report(tokens=1)
        right = _report(tokens=1)
        right["rows"][0]["tokens"] = True
        got = compare.compare(left, right)
        self.assertFalse(got["per_request"][0]["completion_counts_equal"])
        self.assertIn("completion_counts_differ", got["issues"])
        self.assertFalse(got["qualified"])

        left_meta = _report()
        right_meta = _report()
        right_meta["thinking"] = {"thinking": "off", "enabled": 0}
        got_meta = compare.compare(left_meta, right_meta)
        self.assertIn("thinking_differ", got_meta["issues"])
        self.assertFalse(got_meta["qualified"])

    def test_non_null_falsy_error_is_not_verified(self):
        bad = _report()
        bad["rows"][0]["error"] = ""
        self.assertFalse(compare.usage_verified(bad["rows"][0]))
        self.assertFalse(compare.time_verified(bad["rows"][0]))
        self.assertFalse(compare.qualify(bad))

    def test_deep_nested_thinking_metadata_avoids_recursion_error_and_preserves_types(self):
        def nested_meta(leaf, depth=450):
            node = leaf
            for _ in range(depth):
                node = {"nested": [node]}
            return {"thinking": "off", "extra": node}

        left_equal = json.loads(json.dumps({**_report(), "thinking": nested_meta(False)}))
        right_equal = json.loads(json.dumps({**_report(), "thinking": nested_meta(False)}))
        got_equal = compare.compare(left_equal, right_equal)
        self.assertTrue(got_equal["qualified"])
        self.assertEqual(got_equal["issues"], [])

        right_typed = json.loads(json.dumps({**_report(), "thinking": nested_meta(0)}))
        got_typed = compare.compare(left_equal, right_typed)
        self.assertFalse(got_typed["qualified"])
        self.assertIn("thinking_differ", got_typed["issues"])

        cli_depth = (cli._MAX_RECEIPT_JSON_DEPTH - 4) // 2
        cli_left = {**_report(), "thinking": nested_meta(False, depth=cli_depth)}
        cli_right = {**_report(), "thinking": nested_meta(False, depth=cli_depth)}
        cli_typed = {**_report(), "thinking": nested_meta(0, depth=cli_depth)}

        with tempfile.TemporaryDirectory() as tmp:
            a_path = Path(tmp) / "a.json"
            b_path = Path(tmp) / "b.json"
            c_path = Path(tmp) / "c.json"
            a_path.write_text(json.dumps(cli_left), encoding="utf-8")
            b_path.write_text(json.dumps(cli_right), encoding="utf-8")
            c_path.write_text(json.dumps(cli_typed), encoding="utf-8")
            out_ok = io.StringIO()
            with contextlib.redirect_stdout(out_ok):
                code_ok = cli.main(["compare", str(a_path), str(b_path)])
            self.assertEqual(code_ok, 0)
            self.assertTrue(json.loads(out_ok.getvalue())["qualified"])
            out_diff = io.StringIO()
            with contextlib.redirect_stdout(out_diff):
                code_diff = cli.main(["compare", str(a_path), str(c_path)])
            self.assertEqual(code_diff, 1)
            self.assertIn("thinking_differ", json.loads(out_diff.getvalue())["issues"])


if __name__ == "__main__":
    unittest.main()
