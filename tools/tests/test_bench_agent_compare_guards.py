"""Regression guards for bench_agent_compare JSON depth, tree validation, and CLI writes."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import bench_agent_compare as compare
from bench_agent_trace import digest, request_schedule


def _make_receipt(ttft=0.25, cached=0):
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
            "tokens": 2,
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


class BenchAgentCompareGuardsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_loads_receipt_enforces_depth_finite_floats_unique_keys_and_allows_bracket_strings(self):
        deep = '{"x":' + "[" * 130 + "0" + "]" * 130 + "}"
        with self.assertRaisesRegex(ValueError, "depth"):
            compare.loads_receipt(deep)

        for label, raw in (
            ("nan", '{"x": NaN}'),
            ("inf", '{"x": Infinity}'),
            ("ovf", '{"x": 1e309}'),
            ("dup", '{"a": 1, "a": 2}'),
            ("arr", "[1, 2]"),
        ):
            with self.subTest(label=label), self.assertRaises(ValueError):
                compare.loads_receipt(raw)

        brackets = "[" * 200 + '"]' * 200
        parsed = compare.loads_receipt(json.dumps({"note": brackets}))
        self.assertEqual(parsed["note"], brackets)

    def test_validate_and_helpers_reject_non_finite_or_cyclic_metadata_and_non_dict_rows(self):
        for bad_row in (None, [], "row", 42):
            with self.subTest(bad_row=bad_row):
                self.assertFalse(compare.usage_verified(bad_row))
                self.assertFalse(compare.time_verified(bad_row))
                self.assertFalse(compare.token_verified(bad_row))

        with self.assertRaisesRegex(ValueError, "invalid_rows"):
            compare.summarize("not-a-list")
        summary = compare.summarize([None])
        self.assertEqual(summary["cache_evidence"], "unverified")
        self.assertIsNone(summary["rebuilt_rows"])
        self.assertIsNone(summary["ttft_sum_s"])

        for bad_val in (float("inf"), float("-inf"), float("nan")):
            with self.subTest(bad_val=bad_val):
                rep = _make_receipt()
                rep["thinking"]["bad"] = bad_val
                with self.assertRaisesRegex(ValueError, "invalid_fixture_evidence"):
                    compare.validate(rep)

        cyclic = _make_receipt()
        cyclic["thinking"]["self"] = cyclic["thinking"]
        with self.assertRaisesRegex(ValueError, "invalid_fixture_evidence"):
            compare.validate(cyclic)

        self.assertFalse(compare._same_typed({"v": float("inf")}, {"v": float("inf")}))

    def test_cli_loads_with_depth_guards_writes_atomically_and_refuses_input_overwrite(self):
        left = _make_receipt(ttft=0.5, cached=0)
        right = _make_receipt(ttft=0.25, cached=4)
        a_path = self.root / "a.json"
        b_path = self.root / "b.json"
        out_path = self.root / "nested" / "cmp.json"
        a_path.write_text(json.dumps(left), encoding="utf-8")
        b_path.write_text(json.dumps(right), encoding="utf-8")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = compare.main([str(a_path), str(b_path), "--output", str(out_path)])
        self.assertEqual(code, 0)
        saved = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertTrue(saved["qualified"])
        self.assertEqual(saved, json.loads(buf.getvalue()))
        self.assertEqual(list(out_path.parent.glob(".*.tmp")), [])

        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            compare.main([str(a_path), str(b_path), "--output", str(a_path)])
        self.assertEqual(raised.exception.code, 2)

        deep_path = self.root / "deep.json"
        deep_path.write_text('{"x":' + "[" * 130 + "0" + "]" * 130 + "}", encoding="utf-8")
        buf_err = io.StringIO()
        with contextlib.redirect_stdout(buf_err):
            code_err = compare.main([str(deep_path), str(b_path)])
        self.assertEqual(code_err, 2)
        self.assertFalse(json.loads(buf_err.getvalue())["qualified"])


if __name__ == "__main__":
    unittest.main()
