"""bench_tail_turns' fixture and verdict, without a model."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_tail_turns


def row(state="reused", sha="a" * 64, complete=True, output="c" * 64, tool=None):
    return {"complete": complete, "tokens": 8, "cache_state": state, "token_sha": sha[:12], "token_sha256": sha,
            "output_sha256": output, "tool_sha256": tool, "error": None}


class TailTurns(unittest.TestCase):
    def test_conversation_repeats_and_alternates_roles(self):
        chat, state = bench_tail_turns.conversation(3, 10, 1234)
        self.assertEqual((chat, state), bench_tail_turns.conversation(3, 10, 1234))
        self.assertNotEqual(chat, bench_tail_turns.conversation(3, 10, 1235)[0])
        self.assertEqual([m["role"] for m in chat], ["user", "assistant"] * 3)
        self.assertEqual(len(chat[0]["content"].split()), 10)
        self.assertNotEqual(bench_tail_turns.words(5, state)[0], bench_tail_turns.words(5, 1234)[0])

    def test_later_turns_must_reuse_a_prefix(self):
        self.assertTrue(bench_tail_turns.qualify([row("cold"), row(), row()]))
        self.assertFalse(bench_tail_turns.qualify([row("cold"), row("cold")]))
        self.assertFalse(bench_tail_turns.qualify([row("cold"), row(complete=False)]))
        self.assertFalse(bench_tail_turns.qualify([]))

    def test_reference_hashes_must_match_turn_by_turn(self):
        rows = [row("cold"), row(), row(sha="b" * 64)]
        self.assertTrue(bench_tail_turns.qualify(rows, [row("cold"), row(), row(sha="b" * 64)]))
        self.assertFalse(bench_tail_turns.qualify(rows, [row("cold"), row(), row()]))
        self.assertFalse(bench_tail_turns.qualify(rows, rows[:2]))

    def test_matching_hashes_do_not_override_reference_counts_or_completion(self):
        rows = [row("cold"), row()]
        self.assertTrue(bench_tail_turns.qualify(rows, [row("cold"), row("cold")]))
        for changes in ({"tokens": 7}, {"tokens": 8.0}, {"tokens": None}, {"complete": 1}):
            with self.subTest(changes=changes):
                self.assertFalse(bench_tail_turns.qualify(rows, [row("cold"), dict(row(), **changes)]))
        self.assertFalse(bench_tail_turns.qualify([dict(row(), tokens=1)], [dict(row(), tokens=True)]))

    def test_every_row_needs_an_observed_output(self):
        self.assertFalse(bench_tail_turns.qualify([row("cold"), row(output=None)]))
        self.assertFalse(bench_tail_turns.qualify([row("cold", output="short"), row()]))
        self.assertFalse(bench_tail_turns.qualify([row("cold"), row()], [row("cold"), row(output=None)]))

    def test_equal_tokens_with_another_output_fail(self):
        self.assertFalse(bench_tail_turns.qualify([row("cold"), row()], [row("cold"), row(output="d" * 64)]))

    def test_tool_calls_must_match_when_present(self):
        rows = [row("cold"), row(tool="e" * 64)]
        self.assertTrue(bench_tail_turns.qualify(rows, [row("cold"), row(tool="e" * 64)]))
        self.assertFalse(bench_tail_turns.qualify(rows, [row("cold"), row(tool="f" * 64)]))
        self.assertFalse(bench_tail_turns.qualify(rows, [row("cold"), row()]))
        self.assertFalse(bench_tail_turns.qualify([row("cold"), row()], [row("cold"), row(tool="e" * 64)]))

    def test_qualify_and_same_turn_reject_strict_type_and_shape_errors(self):
        self.assertFalse(bench_tail_turns.qualify([row("cold", complete=1), row()]))
        self.assertFalse(bench_tail_turns.qualify([row("cold"), dict(row(), tokens=True)]))
        self.assertFalse(bench_tail_turns.qualify([row("cold"), dict(row(), tokens=-1)]))
        missing_state = row()
        del missing_state["cache_state"]
        self.assertFalse(bench_tail_turns.qualify([row("cold"), missing_state]))
        self.assertFalse(bench_tail_turns.qualify([row("cold"), row()], "ab"))
        self.assertFalse(bench_tail_turns.qualify([row("cold"), row()], [row("cold"), None]))
        self.assertFalse(bench_tail_turns.same_turn({"token_sha256": "a" * 64}, {"token_sha256": "a" * 64}))
        self.assertFalse(bench_tail_turns.same_turn(row(), None))

    def test_main_validates_compare_file_before_streaming_and_filters_nonfinite_ttft(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "bad.json"
            bad.write_text("[]", encoding="utf-8")
            with mock.patch.object(bench_tail_turns.bench, "stream") as stream_mock, \
                 contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    bench_tail_turns.main([
                        "http://127.0.0.1:8080", "demo", "--messages", "1", "--user-words", "2",
                        "--tail-words", "2", "--turns", "1", "--tokens", "4", "--compare-file", str(bad),
                    ])
            self.assertEqual(caught.exception.code, 2)
            stream_mock.assert_not_called()

        fake_runs = [
            {**row("cold"), "ttft_s": 0.1},
            {**row("reused"), "ttft_s": float("nan")},
            {**row("reused"), "ttft_s": True},
        ]
        stdout = io.StringIO()
        with mock.patch.object(bench_tail_turns.bench, "stream", side_effect=fake_runs), \
             mock.patch.object(bench_tail_turns, "receipt", side_effect=lambda r, _role: r), \
             contextlib.redirect_stdout(stdout):
            code = bench_tail_turns.main([
                "http://127.0.0.1:8080", "demo", "--messages", "1", "--user-words", "2",
                "--tail-words", "2", "--turns", "2", "--tokens", "4",
            ])
        report = json.loads(stdout.getvalue())
        self.assertEqual(code, 0)
        self.assertIsNone(report["tail_ttft_median_s"])


if __name__ == "__main__":
    unittest.main()
