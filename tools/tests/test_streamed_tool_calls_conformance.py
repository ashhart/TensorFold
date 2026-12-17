"""Exhaustive tests for byte-by-byte streamed tool-call and parallel call-ID conformance."""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tool_call_conformance as tc


class StrictJsonDepthAndFiniteTests(unittest.TestCase):
    """Verify iterative string-aware depth enforcement and strict non-finite float rejection."""

    def test_braces_and_brackets_inside_strings_do_not_count_toward_depth(self) -> None:
        payload = json.dumps(
            {
                "code": "{{{{[[[[ \\\"{{{\\\" \\\\[[[ ]]]]}}}}",
                "nested": {"escaped": "a\\\"b\\c[{{{"},
            }
        )
        self.assertEqual(tc.validate_json_depth(payload, max_depth=2), 2)
        parsed = tc.parse_strict_json(payload, max_depth=2)
        self.assertEqual(parsed["nested"]["escaped"], "a\\\"b\\c[{{{")

    def test_deep_nesting_fails_iteratively_without_recursion_error(self) -> None:
        deep_arr = "[" * 20000 + "]" * 20000
        with self.assertRaises(tc.JsonDepthError):
            tc.validate_json_depth(deep_arr, max_depth=64)
        with self.assertRaises(tc.JsonDepthError):
            tc.parse_strict_json(deep_arr, max_depth=64)

        at_limit = "[" * 64 + "1" + "]" * 64
        self.assertEqual(tc.validate_json_depth(at_limit, max_depth=64), 64)
        one_over = "[" * 65 + "1" + "]" * 65
        with self.assertRaises(tc.JsonDepthError):
            tc.validate_json_depth(one_over, max_depth=64)

    def test_enforces_hard_max_json_depth_ceiling_of_128(self) -> None:
        self.assertEqual(tc.MAX_JSON_DEPTH, 128)
        at_max = "[" * 128 + "1" + "]" * 128
        over_max = "[" * 129 + "1" + "]" * 129
        self.assertEqual(tc.validate_json_depth(at_max, max_depth=128), 128)
        self.assertIsInstance(tc.parse_strict_json(at_max, max_depth=128), list)
        with self.assertRaises(tc.JsonDepthError):
            tc.validate_json_depth(over_max, max_depth=128)
        with self.assertRaises(tc.JsonDepthError):
            tc.parse_strict_json(over_max, max_depth=128)
        for bad_limit in (129, 256, -1, True):
            with self.subTest(bad_limit=bad_limit):
                with self.assertRaises(ValueError):
                    tc.validate_json_depth("{}", max_depth=bad_limit)
                with self.assertRaises(ValueError):
                    tc.parse_strict_json("{}", max_depth=bad_limit)
                with self.assertRaises(ValueError):
                    tc.reassemble_sse_tool_calls([b"data: [DONE]\n\n"], max_depth=bad_limit)
                with self.assertRaises(ValueError):
                    tc.reassemble_sse_tool_calls_by_choice([b"data: [DONE]\n\n"], max_depth=bad_limit)

    def test_mismatched_containers_and_unterminated_strings_fail(self) -> None:
        for bad in ('{"a":[1,2}', '{"a":"unterminated', '{"a":"bad\nctrl"}', "[]]", "{"):
            with self.subTest(bad=bad), self.assertRaises(tc.JsonSyntaxError):
                tc.validate_json_depth(bad, max_depth=16)

    def test_rejects_all_non_finite_floats_including_overflow(self) -> None:
        samples = (
            '{"x": NaN}',
            '{"x": Infinity}',
            '{"x": -Infinity}',
            '{"nested": [1, {"v": 1e500}]}',
            '{"nested": [1, {"v": -1e309}]}',
        )
        for raw in samples:
            with self.subTest(raw=raw), self.assertRaises(tc.NonFiniteJsonError):
                tc.parse_strict_json(raw, max_depth=16)


class ByteByByteStreamSplittingTests(unittest.TestCase):
    """Verify every single byte split across names, arguments, UTF-8, quotes, framing, and nesting."""

    def setUp(self) -> None:
        self.complex_calls = [
            tc.ToolCallSpec(
                index=0,
                call_id="call_edit_utf8_0",
                name="apply_workspace_patch",
                arguments={
                    "path": "src/café_🚀_模块.py",
                    "patch": "def f():\n    return \"quoted \\\"value\\\" with \\\\ slash\"",
                    "meta": {"lines": [1, 2, {"note": "日本語✨", "flags": {"exact": True}}]},
                },
            ),
            tc.ToolCallSpec(
                index=1,
                call_id="call_search_nested_1",
                name="grep_repository_symbols",
                arguments={
                    "query": "\"foo{bar}[baz]\" — café",
                    "filters": [{"glob": "**/*.zig"}, {"exclude": ["dist/{tmp}"]}],
                },
            ),
        ]

    def test_exhaustive_every_single_byte_offset_across_lf_crlf_and_bare_cr(self) -> None:
        report = tc.verify_all_byte_splits(self.complex_calls, max_depth=16)
        self.assertGreater(report["wire_offsets_checked"], 3000)
        self.assertGreater(report["field_offsets_checked"], 50)
        self.assertEqual(report["failures"], 0)

    def test_one_byte_at_a_time_interleaved_parallel_calls_in_all_three_framings(self) -> None:
        for eol in tc.VALID_LINE_ENDINGS:
            with self.subTest(eol=eol):
                wire = tc.encode_sse_tool_call_chunks(
                    self.complex_calls,
                    interleave_delta_step=1,
                    line_ending=eol,
                )
                single_bytes = [wire[i : i + 1] for i in range(len(wire))]
                calls = tc.reassemble_sse_tool_calls(single_bytes, max_depth=16)
                self.assertEqual(len(calls), 2)
                for got, exp in zip(calls, self.complex_calls):
                    self.assertEqual(got.choice_index, 0)
                    self.assertEqual(got.index, exp.index)
                    self.assertEqual(got.call_id, exp.call_id)
                    self.assertEqual(got.name, exp.name)
                    self.assertEqual(got.arguments, exp.arguments)

    def test_split_crlf_does_not_invent_blank_line_between_multiline_data_fields(self) -> None:
        for eol in (b"\n", b"\r\n", b"\r"):
            raw = (
                b'data: {"choices":[{"index":0,"delta":{"tool_calls":['
                + eol
                + b'data: {"index":0,"id":"call_ml","type":"function","function":{"name":"read","arguments":"{\\"a\\":1}"}}'
                + b"]}}]}"
                + eol
                + eol
                + b"data: [DONE]"
                + eol
                + eol
            )
            with self.subTest(eol=eol):
                for offset in range(1, len(raw)):
                    got = tc.reassemble_sse_tool_calls([raw[:offset], raw[offset:]], max_depth=16)
                    self.assertEqual(len(got), 1)
                    self.assertEqual(got[0].call_id, "call_ml")
                    self.assertEqual(got[0].arguments, {"a": 1})

    def test_stream_rejects_missing_done_conflicting_id_nonfinite_and_invalid_utf8(self) -> None:
        wire = tc.encode_sse_tool_call_chunks([self.complex_calls[0]])
        without_done = wire.replace(b"data: [DONE]\n\n", b"")
        with self.assertRaises(tc.IncompleteStreamError):
            tc.reassemble_sse_tool_calls([without_done])

        conflict = (
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function",'
            b'"function":{"name":"run","arguments":"{\\"a\\":1}"}}]}}]}\n\n'
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_b",'
            b'"function":{"arguments":""}}]}}]}\n\n'
            b"data: [DONE]\n\n"
        )
        with self.assertRaises(tc.ConformanceError):
            tc.reassemble_sse_tool_calls([conflict])

        non_finite_args = (
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_nf","type":"function",'
            b'"function":{"name":"calc","arguments":"{\\"x\\": 1e500}"}}]}}]}\n\n'
            b"data: [DONE]\n\n"
        )
        with self.assertRaises(tc.NonFiniteJsonError):
            tc.reassemble_sse_tool_calls([non_finite_args])

        with self.assertRaises(tc.ConformanceError):
            tc.reassemble_sse_tool_calls([b"data: \xff\xfe\n\ndata: [DONE]\n\n"])


class CompletionChoiceIsolationTests(unittest.TestCase):
    """Verify completion-choice boundary isolation and multi-choice streaming semantics."""

    def test_cross_choice_fragments_cannot_fabricate_complete_tool_call(self) -> None:
        cross_choice = (
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function",'
            b'"function":{"name":"read","arguments":"{"}}]}}]}\n\n'
            b'data: {"choices":[{"index":1,"delta":{"tool_calls":[{"index":0,'
            b'"function":{"arguments":"}"}}]}}]}\n\n'
            b"data: [DONE]\n\n"
        )
        with self.assertRaises(tc.ConformanceError):
            tc.reassemble_sse_tool_calls([cross_choice])
        with self.assertRaises(tc.ConformanceError):
            tc.reassemble_sse_tool_calls_by_choice([cross_choice])

    def test_genuine_multichoice_stream_isolates_same_tool_index_across_choices(self) -> None:
        specs = [
            tc.ToolCallSpec(index=0, call_id="call_c0", name="read_file", arguments={"p": "a.zig"}, choice_index=0),
            tc.ToolCallSpec(index=0, call_id="call_c1", name="read_file", arguments={"p": "b.zig"}, choice_index=1),
            tc.ToolCallSpec(index=1, call_id="call_c1_b", name="run_tests", arguments={"k": "v"}, choice_index=1),
        ]
        for eol in tc.VALID_LINE_ENDINGS:
            with self.subTest(eol=eol):
                wire = tc.encode_sse_tool_call_chunks(specs, interleave_delta_step=1, line_ending=eol)
                chunks = [wire[i : i + 1] for i in range(len(wire))]
                with self.assertRaises(tc.ConformanceError):
                    tc.reassemble_sse_tool_calls(chunks)
                by_choice = tc.reassemble_sse_tool_calls_by_choice(chunks)
                self.assertEqual(sorted(by_choice), [0, 1])
                self.assertEqual([c.call_id for c in by_choice[0]], ["call_c0"])
                self.assertEqual([c.call_id for c in by_choice[1]], ["call_c1", "call_c1_b"])
                self.assertEqual(by_choice[0][0].arguments, {"p": "a.zig"})
                self.assertEqual(by_choice[1][0].arguments, {"p": "b.zig"})

    def test_rejects_missing_or_invalid_choice_index(self) -> None:
        bad_choices = (
            b'{"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"r","arguments":"{}"}}]}}',
            b'{"index":-1,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"r","arguments":"{}"}}]}}',
            b'{"index":true,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"r","arguments":"{}"}}]}}',
            b'{"index":1.5,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"r","arguments":"{}"}}]}}',
            b'{"index":"0","delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"r","arguments":"{}"}}]}}',
        )
        for raw_choice in bad_choices:
            wire = b'data: {"choices":[' + raw_choice + b"]}\n\ndata: [DONE]\n\n"
            with self.subTest(raw_choice=raw_choice), self.assertRaises(tc.ConformanceError):
                tc.reassemble_sse_tool_calls_by_choice([wire])

    def test_strict_json_equal_distinguishes_int_bool_and_float(self) -> None:
        self.assertTrue(tc._strict_json_equal({"a": [1, True, 1.0]}, {"a": [1, True, 1.0]}))
        self.assertFalse(tc._strict_json_equal({"a": 1}, {"a": True}))
        self.assertFalse(tc._strict_json_equal({"a": 1}, {"a": 1.0}))
        self.assertFalse(tc._strict_json_equal({"a": True}, {"a": 1.0}))


class ParallelCallIdMappingTests(unittest.TestCase):
    """Verify out-of-order and reverse parallel tool-result call-ID mapping with zero swaps."""

    def setUp(self) -> None:
        self.specs = [
            tc.ToolCallSpec(index=0, call_id="call_alpha", name="read_file", arguments={"p": "a.zig"}),
            tc.ToolCallSpec(index=1, call_id="call_beta", name="run_tests", arguments={"p": "b.zig"}),
            tc.ToolCallSpec(index=2, call_id="call_gamma", name="git_diff", arguments={"p": "c.zig"}),
        ]
        wire = tc.encode_sse_tool_call_chunks(self.specs, interleave_delta_step=2)
        self.calls = tc.reassemble_sse_tool_calls([wire])
        self.results = [
            tc.ToolResultMessage(tool_call_id="call_alpha", content="alpha-payload"),
            tc.ToolResultMessage(tool_call_id="call_beta", content="beta-payload"),
            tc.ToolResultMessage(tool_call_id="call_gamma", content="gamma-payload"),
        ]

    def test_all_permutations_including_reverse_map_with_zero_swaps(self) -> None:
        for perm in itertools.permutations(self.results):
            with self.subTest(order=[r.tool_call_id for r in perm]):
                paired = tc.map_parallel_tool_results(self.calls, perm)
                self.assertEqual([p.call.call_id for p in paired], ["call_alpha", "call_beta", "call_gamma"])
                self.assertEqual([p.result.content for p in paired], ["alpha-payload", "beta-payload", "gamma-payload"])
                for p in paired:
                    self.assertEqual(p.call.call_id, p.result.tool_call_id)
                    self.assertEqual(perm[p.result_arrival_index], p.result)

    def test_rejects_duplicate_missing_unknown_empty_and_cross_choice_call_ids(self) -> None:
        with self.assertRaises(tc.CallIdMappingError):
            tc.map_parallel_tool_results(self.calls, [self.results[0], self.results[0], self.results[2]])
        with self.assertRaises(tc.CallIdMappingError):
            tc.map_parallel_tool_results(self.calls, [self.results[0], self.results[1]])
        with self.assertRaises(tc.CallIdMappingError):
            tc.map_parallel_tool_results(
                self.calls,
                [self.results[0], self.results[1], tc.ToolResultMessage("call_unknown", "x")],
            )
        with self.assertRaises(tc.CallIdMappingError):
            tc.map_parallel_tool_results(
                self.calls,
                [self.results[0], self.results[1], tc.ToolResultMessage("   ", "x")],
            )
        mixed = [
            self.calls[0],
            tc.ReassembledToolCall(index=0, call_id="call_c1", name="read", raw_arguments="{}", arguments={}, choice_index=1),
        ]
        with self.assertRaises(tc.CallIdMappingError):
            tc.map_parallel_tool_results(
                mixed,
                [self.results[0], tc.ToolResultMessage("call_c1", "c1")],
            )

    def test_builtin_conformance_suite_passes(self) -> None:
        summary = tc.run_builtin_conformance()
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["failures"], 0)
        self.assertGreater(summary["wire_offsets_checked"], 3000)


class ExtraStreamGuardsTests(unittest.TestCase):
    """Verify CRLF/bare-CR framing, streamed depth bounds, non-object arguments, and CLI summary."""

    def test_crlf_and_cr_framing_and_streamed_argument_depth_limit(self) -> None:
        for eol in (b"\r\n", b"\r"):
            with self.subTest(eol=eol):
                wire = (
                    b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_eol","type":"function",'
                    b'"function":{"name":"deep","arguments":"{\\"a\\":[[[1]]]}"}}]}}]}'
                    + eol
                    + eol
                    + b"data: [DONE]"
                    + eol
                    + eol
                )
                ok = tc.reassemble_sse_tool_calls([wire[:17], wire[17:]], max_depth=8)
                self.assertEqual(ok[0].arguments, {"a": [[[1]]]})
                with self.assertRaises(tc.JsonDepthError):
                    tc.reassemble_sse_tool_calls([wire], max_depth=3)

    def test_rejects_non_object_arguments_and_duplicate_assistant_call_ids(self) -> None:
        non_obj = (
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_arr","type":"function",'
            b'"function":{"name":"bad","arguments":"[1,2,3]"}}]}}]}\n\n'
            b"data: [DONE]\n\n"
        )
        with self.assertRaises(tc.ConformanceError):
            tc.reassemble_sse_tool_calls([non_obj])

        dup_ids = (
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"same_id","type":"function",'
            b'"function":{"name":"a","arguments":"{}"}}]}}]}\n\n'
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"same_id","type":"function",'
            b'"function":{"name":"b","arguments":"{}"}}]}}]}\n\n'
            b"data: [DONE]\n\n"
        )
        with self.assertRaises(tc.ConformanceError):
            tc.reassemble_sse_tool_calls([dup_ids])

    def test_cli_main_emits_valid_json_receipt_and_enforces_max_depth_128(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = tc.main(["--max-depth", "128"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["max_depth"], 128)
        self.assertEqual(parsed["failures"], 0)

        for bad_arg in ("129", "-1"):
            err_buf = io.StringIO()
            with self.subTest(bad_arg=bad_arg):
                with contextlib.redirect_stdout(err_buf):
                    rc = tc.main(["--max-depth", bad_arg])
                self.assertEqual(rc, 1)
                err_doc = json.loads(err_buf.getvalue())
                self.assertFalse(err_doc["ok"])
                self.assertIn("128", err_doc["error"])


if __name__ == "__main__":
    unittest.main()
