"""Regression guards for EK stream JSON depth, speculative, and row shape validation."""
import json
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / "boxq"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ek_stream
from ek_fixture import frames, lines, sample


class EkStreamGuardsTests(unittest.TestCase):
    def test_read_stream_rejects_deep_and_non_finite_json_while_allowing_bracket_strings(self):
        nested = "[" * 130 + "0" + "]" * 130
        base = lines(frames())
        deep_line = base[0][:-1] + ',"extra":' + nested + "}"
        got = ek_stream.read_stream([deep_line, *base[1:]])
        self.assertIsNotNone(got["error"])

        for bad_num in ("NaN", "Infinity", "-Infinity", "1e309"):
            with self.subTest(bad_num=bad_num):
                bad_line = base[0][:-1] + ',"extra":' + bad_num + "}"
                res = ek_stream.read_stream([bad_line, *base[1:]])
                self.assertIsNotNone(res["error"])

        fs = frames()
        fs[1]["choices"] = [{"text": "[" * 200 + '"]' * 200}]
        ok = ek_stream.read_stream(lines(fs))
        self.assertIsNone(ok["error"])
        self.assertTrue(ok["done"])

    def test_read_stream_rejects_whitespace_identity_and_malformed_or_conflicting_fields(self):
        cases = {
            "blank_id": lambda fs: [f.update(id="   ") for f in fs],
            "blank_model": lambda fs: [f.update(model=" \t ") for f in fs],
            "bad_speculative_type": lambda fs: fs[-1].update(speculative="bad"),
            "impossible_speculative_drafts": lambda fs: fs[-1].update(
                speculative={"rounds": 0, "drafted": 1, "accepted": 0}
            ),
            "conflicting_speculative": lambda fs: fs[1].update(
                speculative={"rounds": 1, "drafted": 1, "accepted": 1}
            ),
            "falsy_nonlist_choices": lambda fs: fs[1].update(choices=""),
            "falsy_nonstr_text": lambda fs: fs[1]["choices"][0].update(text=0),
            "falsy_nondict_logprobs": lambda fs: fs[1]["choices"][0].update(logprobs=[]),
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                fs = frames()
                mutate(fs)
                got = ek_stream.read_stream(lines(fs))
                self.assertIsNotNone(got["error"], name)

        got = ek_stream.read_stream(lines(frames()), clock=lambda: float("nan"))
        self.assertIsNotNone(got["error"])

    def test_speculative_counts_rejects_drafted_without_rounds(self):
        bad = {"speculative": {"rounds": 0, "drafted": 2, "accepted": 0}}
        self.assertIsNone(ek_stream.speculative_counts(bad))
        self.assertTrue(ek_stream.row_errors(sample(speculative=bad["speculative"])))

    def test_row_errors_rejects_non_bool_done_blank_request_id_and_dict_batches_or_anchors(self):
        cases = {
            "non_bool_done_int": sample(done=1),
            "non_bool_done_str": sample(done="true"),
            "blank_request_id": sample(request_id="   "),
            "dict_batch_container": sample(batches={(10, 0, 3): 1, (11, 3, 3): 1}),
            "dict_batch_entry": sample(batches=[{0: 10, 1: 0, 2: 3}, {0: 11, 1: 3, 2: 3}]),
            "dict_anchor_container": sample(anchors={(1, 3, 12): 1, (1, 6, 15): 1}),
            "dict_anchor_entry": sample(anchors=[{0: 1, 1: 3, 2: 12}, {0: 1, 1: 6, 2: 15}]),
        }
        for name, row in cases.items():
            with self.subTest(case=name):
                self.assertTrue(ek_stream.row_errors(row), name)
        self.assertEqual(ek_stream.row_errors(sample()), [])
        self.assertTrue(json.dumps(sample()))


if __name__ == "__main__":
    unittest.main()
