"""Regression tests for SSE JSON depth, finite-number, and fixture bounds guards in bench_burst_test.py."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_burst_test as burst_test


class BenchBurstTestHardeningTests(unittest.TestCase):
    def test_parse_enforces_iterative_depth_finite_floats_unique_keys_and_bracket_strings(self):
        deep_129 = b"data: " + (('{"a":' * 129) + "1" + ("}" * 129)).encode() + b"\n"
        deep_128 = b"data: " + (('{"a":' * 128) + "1" + ("}" * 128)).encode() + b"\n"
        escaped_brackets = b"data: " + json.dumps({"note": ('\\"[' * 100) + '\\\\"' + ("[" * 200)}).encode() + b"\n"

        base = burst_test.frames()
        self.assertEqual(burst_test.parse([base[0], deep_128, *base[1:]])["ids"], [7, 8])
        self.assertEqual(burst_test.parse([base[0], escaped_brackets, *base[1:]])["text"], "42")

        for label, bad_line in (
            ("deep_129", deep_129),
            ("nan", b'data: {"x": NaN}\n'),
            ("overflow_float", b'data: {"x": 1e309}\n'),
            ("dup_key", b'data: {"a": 1, "a": 2}\n'),
            ("bad_utf8", b"data: \xff\xfe\n"),
        ):
            with self.subTest(case=label), self.assertRaises(ValueError):
                burst_test.parse([base[0], bad_line, *base[1:]])

    def test_parse_guards_start_line_types_uint32_tokens_and_bool_usage(self):
        base = burst_test.frames()
        for bad_start in (True, False, float("nan"), float("inf"), 10**400, "0"):
            with self.subTest(start=bad_start), self.assertRaises(ValueError):
                burst_test.parse(base, start=bad_start)

        for bad_events in (b"data: [DONE]", "data: [DONE]", ["not-bytes"]):
            with self.subTest(events=bad_events), self.assertRaises(ValueError):
                burst_test.parse(bad_events)

        for bad_ids in ([-1], [1 << 32], [10**400]):
            lines = burst_test.frames()
            lines[0] = b"data: " + json.dumps({
                "object": "tensorfold.token.chunk", "version": 1, "offset": 0, "token_ids": bad_ids,
            }).encode()
            with self.subTest(token_ids=bad_ids), self.assertRaises(ValueError):
                burst_test.parse(lines)

        bool_usage = [
            b'data: {"object":"tensorfold.token.chunk","version":1,"offset":0,"token_ids":[7]}',
            b'data: {"choices":[{"delta":{"content":"42"},"finish_reason":"stop"}]}',
            b'data: {"usage":{"prompt_tokens":true,"completion_tokens":true,"prompt_tokens_details":{"cached_tokens":false}}}',
            b"data: [DONE]",
        ]
        with self.assertRaises(ValueError):
            burst_test.parse(bool_usage)

    def test_frames_and_group_validate_arguments_and_preserve_defaults(self):
        default_group = burst_test.group()
        self.assertEqual(default_group["phase"], "test")
        self.assertEqual(default_group["replies"][0]["ids"], [7, 8])

        for label, kwargs in (
            ("empty_ids", {"token_ids": []}),
            ("bool_id", {"token_ids": [True]}),
            ("overflow_id", {"token_ids": [1 << 32]}),
            ("bad_content", {"content": 123}),
            ("zero_prompt", {"prompt_tokens": 0}),
            ("cached_gt_prompt", {"prompt_tokens": 4, "cached_tokens": 5}),
            ("bool_cached", {"cached_tokens": False}),
        ):
            with self.subTest(frames=label), self.assertRaises(ValueError):
                burst_test.frames(**kwargs)

        for label, kwargs in (
            ("empty_phase", {"phase": ""}),
            ("ctrl_phase", {"phase": "bad\nphase"}),
            ("bool_item", {"item": True}),
            ("neg_item", {"item": -1}),
        ):
            with self.subTest(group=label), self.assertRaises(ValueError):
                burst_test.group(**kwargs)


if __name__ == "__main__":
    unittest.main()
