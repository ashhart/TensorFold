"""Exercise qualification client exit codes with synthetic responses and no sockets."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]


def digest(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def run_client(script, args, answer):
    def urlopen(request, **_):
        body = json.loads(request.data)
        payload = answer(request.full_url.rsplit("/", 1)[-1], body)
        return io.BytesIO(json.dumps(payload).encode())

    output = io.StringIO()
    with mock.patch.object(sys, "argv", [script, *args]), mock.patch("urllib.request.urlopen", urlopen):
        with mock.patch.dict("os.environ", {"EXL3_GATE_BENCH": "0"}), contextlib.redirect_stdout(output):
            try:
                runpy.run_path(str(ROOT / "tools" / script), run_name="__main__")
            except SystemExit as error:
                return error.code, output.getvalue()
    return 0, output.getvalue()


class GateStatus(unittest.TestCase):
    def serve(self, plain, drafted, *, early_bad=False):
        wanted = digest([10, 11, 12])

        def answer(_, body):
            good = drafted if body.get("draft", True) else plain
            if early_bad and body["prompt"] == [2]:
                good = True
            return {
                "choices": [{"text": "synthetic"}],
                "tensorfold": {"token_sha256": wanted if good else digest([99]),
                               "tokens_per_second": 10, "prefill_seconds": 0.1,
                               "drafts": body.get("draft", True)},
            }

        with tempfile.TemporaryDirectory() as directory:
            golden = Path(directory) / "golden.json"
            prompts = [{"name": "first", "ids": [1], "greedy_ids": [10, 11, 12]}]
            if early_bad:
                prompts.append({"name": "second", "ids": [2], "greedy_ids": [10, 11, 12]})
            golden.write_text(json.dumps({"prompts": prompts}))
            return run_client("exl3_serve_gate.py", ["1", str(golden)], answer)

    def needle(self, *, correct=True, parity=True, request_error=False):
        def answer(endpoint, body):
            if endpoint == "tokenize":
                return {"count": 1024}
            if request_error:
                raise OSError("synthetic request failure")
            plain = body.get("draft") is False
            return {
                "usage": {"prompt_tokens": 1024},
                "choices": [{"message": {"content": "7391-4826" if correct else "wrong"}}],
                "tensorfold": {"token_sha256": "same" if parity or plain else "different",
                               "tokens_per_second": 10, "prefill_seconds": 0.1},
            }

        with tempfile.TemporaryDirectory() as directory:
            text = Path(directory) / "hay.txt"
            text.write_text("synthetic filler\n" * 500)
            return run_client("exl3_longctx_client.py", ["1", "needle", "1024", "1", str(text)], answer)

    def test_serving_accepts_both_golden(self):
        code, output = self.serve(True, True)
        self.assertEqual(code, 0, output)
        self.assertIn("every prompt: True", output)

    def test_serving_rejects_matching_replies_that_both_miss_golden(self):
        code, output = self.serve(False, False)
        self.assertEqual(code, 1, output)
        self.assertIn('"drafted_equals_undrafted": true', output)
        self.assertIn('"golden_ok": false', output)

    def test_serving_rejects_plain_mismatch(self):
        code, output = self.serve(False, True)
        self.assertEqual(code, 1, output)

    def test_serving_rejects_drafted_mismatch(self):
        code, output = self.serve(True, False)
        self.assertEqual(code, 1, output)

    def test_serving_keeps_an_earlier_failure_when_a_later_prompt_passes(self):
        code, output = self.serve(False, False, early_bad=True)
        self.assertEqual(code, 1, output)
        self.assertIn('"golden_ok": true', output)
        self.assertIn('"golden_ok": false', output)

    def test_needle_accepts_answer_and_parity(self):
        code, output = self.needle()
        self.assertIn("NEEDLE ALL OK", output)
        self.assertEqual(code, 0, output)

    def test_needle_rejects_wrong_answer_with_matching_tokens(self):
        code, output = self.needle(correct=False)
        self.assertEqual(code, 1, output)
        self.assertIn("NEEDLE NOT ALL OK", output)

    def test_needle_rejects_token_mismatch_with_correct_answers(self):
        code, output = self.needle(parity=False)
        self.assertEqual(code, 1, output)
        self.assertIn("NEEDLE NOT ALL OK", output)

    def test_needle_rejects_recorded_request_failure(self):
        code, output = self.needle(request_error=True)
        self.assertEqual(code, 1, output)
        self.assertIn("ERROR OSError", output)
        self.assertIn("NEEDLE NOT ALL OK", output)


if __name__ == "__main__":
    unittest.main()
