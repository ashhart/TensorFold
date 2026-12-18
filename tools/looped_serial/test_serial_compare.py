"""serial_compare.py on saved captures: exact comparisons, planted faults, and incomplete captures refused with 2."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().with_name("serial_compare.py")
H = [f"{i:064x}" for i in range(8)]


def record(prompt, tokens, hashes, prompt_tokens=5):
    return {"prompt": prompt, "prompt_tokens": prompt_tokens, "tokens": tokens, "logit_sha256": hashes,
            "top1_bits": [0] * len(tokens), "runner_up_ids": [0] * len(tokens), "top2_bits": [0] * len(tokens)}


def capture():
    return [record(0, [11, 12, 13], H[0:3]), record(1, [21, 22], H[3:5], prompt_tokens=9)]


class Compare(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def write(self, name, records):
        path = Path(self.dir.name) / name
        path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in records))
        return str(path)

    def run_compare(self, engine, serial, *flags):
        a, b = self.write("engine.jsonl", engine), self.write("serial.jsonl", serial)
        done = subprocess.run([sys.executable, str(SCRIPT), a, b, *flags], capture_output=True, text=True)
        return done.returncode, done.stdout + done.stderr

    def both_modes(self, engine, serial):
        return [self.run_compare(engine, serial)[0], self.run_compare(engine, serial, "--expect-mismatch")[0]]

    def test_equal_captures_pass_and_a_planted_fault_run_reports_missed(self):
        code, out = self.run_compare(capture(), capture())
        self.assertEqual(code, 0, out)
        self.assertIn("prefill rows equal 2/2, decode rows equal 3/3", out)
        code, out = self.run_compare(capture(), capture(), "--expect-mismatch")
        self.assertEqual(code, 1, out)
        self.assertIn("planted fault MISSED", out)

    def test_one_differing_decode_row_fails_and_is_caught_as_a_planted_fault(self):
        serial = capture()
        serial[0]["logit_sha256"] = [H[0], H[1], H[7]]
        code, out = self.run_compare(capture(), serial)
        self.assertEqual(code, 1, out)
        self.assertIn("first difference at step 2", out)
        code, out = self.run_compare(capture(), serial, "--expect-mismatch")
        self.assertEqual(code, 0, out)
        self.assertIn("planted fault CAUGHT", out)

    def test_differing_tokens_with_equal_rows_still_differ(self):
        serial = capture()
        serial[1]["tokens"] = [21, 99]
        self.assertEqual(self.both_modes(capture(), serial), [1, 0])

    def test_truncated_hashes_with_a_matching_prefix_are_refused_in_both_modes(self):
        engine, serial = capture(), capture()
        engine[0]["logit_sha256"] = H[0:2]
        serial[0]["logit_sha256"] = H[0:2]
        self.assertEqual(self.both_modes(engine, serial), [2, 2])
        self.assertIn("2 logit hashes for 3 tokens", self.run_compare(engine, serial)[1])

    def test_one_truncated_side_is_refused_not_compared_as_a_prefix(self):
        serial = capture()
        serial[0]["logit_sha256"] = H[0:2]
        self.assertEqual(self.both_modes(capture(), serial), [2, 2])

    def test_extra_hashes_are_refused(self):
        engine, serial = capture(), capture()
        engine[1]["logit_sha256"] = H[3:6]
        serial[1]["logit_sha256"] = H[3:6]
        self.assertEqual(self.both_modes(engine, serial), [2, 2])

    def test_empty_rows_are_refused_without_indexing_them(self):
        engine, serial = capture(), capture()
        for r in (engine[0], serial[0]):
            r["tokens"], r["logit_sha256"] = [], []
        codes = self.both_modes(engine, serial)
        self.assertEqual(codes, [2, 2])
        self.assertNotIn("Traceback", self.run_compare(engine, serial)[1])

    def test_empty_captures_are_refused(self):
        self.assertEqual(self.both_modes([], []), [2, 2])

    def test_reordered_prompts_are_refused(self):
        engine, serial = capture(), capture()
        engine.reverse()
        serial.reverse()
        self.assertEqual(self.both_modes(engine, serial), [2, 2])
        swapped = capture()
        swapped[0]["prompt"], swapped[1]["prompt"] = 1, 0
        self.assertEqual(self.both_modes(capture(), swapped), [2, 2])

    def test_unpaired_captures_are_refused(self):
        self.assertEqual(self.both_modes(capture(), capture()[:1]), [2, 2])
        longer = capture()
        longer[0]["prompt_tokens"] = 6
        self.assertEqual(self.both_modes(capture(), longer), [2, 2])
        steps = capture()
        steps[1]["tokens"], steps[1]["logit_sha256"] = [21, 22, 23], H[3:6]
        self.assertEqual(self.both_modes(capture(), steps), [2, 2])

    def test_malformed_records_are_refused(self):
        for broken in ({"prompt": 0}, "[1, 2]", "{not json", record(0, [1, 2], [H[0], "ABC"]),
                       record(0, [1, 2], [H[0], H[1]], prompt_tokens=0), record(True, [1], [H[0]])):
            with self.subTest(broken=broken):
                self.assertEqual(self.both_modes([broken], capture()[:1]), [2, 2])

    def test_usage_errors_are_refused(self):
        a = self.write("engine.jsonl", capture())
        for args in ([a], [a, a, a], [a, a, "--expect-mismatch", "--quiet"]):
            with self.subTest(args=args):
                done = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)
                self.assertEqual(done.returncode, 2)


if __name__ == "__main__":
    unittest.main()
