"""Unit tests for tools/bench_prose_loss.py KL stability and continuation splitting."""
import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_prose_loss as bpl


class TestBenchProseLoss(unittest.TestCase):
    def test_cond_intersection_step_handles_underflowing_candidate_and_reference_logprobs(self) -> None:
        cand_underflow = bpl._cond_intersection_step({"999": -0.1, "202": -3.0}, {"999": -0.1, "202": -800.0})
        self.assertIsNotNone(cand_underflow["kl"])
        self.assertTrue(math.isfinite(cand_underflow["kl"]))
        self.assertGreater(cand_underflow["kl"], 0.0)
        self.assertTrue(math.isfinite(cand_underflow["tvd"]))

        ref_underflow = bpl._cond_intersection_step({"999": -0.1, "202": -800.0}, {"999": -0.1, "202": -3.0})
        self.assertIsNotNone(ref_underflow["kl"])
        self.assertTrue(math.isfinite(ref_underflow["kl"]))
        self.assertTrue(math.isfinite(ref_underflow["tvd"]))

        both_underflow = bpl._cond_intersection_step({"999": -0.1, "202": -800.0}, {"999": -0.1, "202": -800.0})
        self.assertAlmostEqual(both_underflow["kl"], 0.0, places=12)
        self.assertAlmostEqual(both_underflow["tvd"], 0.0, places=12)

    def test_dump_prose_loss_continuation_does_not_overlap_medium_length_book(self) -> None:
        book_text = ("A" * 50000) + ("B" * 50000)
        tokenized_prompts = []

        def fake_post(url, body):
            if url.endswith("/v1/tokenize"):
                tokenized_prompts.append((body["add_special_tokens"], body["prompt"]))
                if body["add_special_tokens"]:
                    return {"tokens": [10, 11, 12]}
                return {"tokens": [21, 22, 23, 24]}
            prompt = body["prompt"]
            rows = [None] + [{str(t): {"logprob": -0.2, "rank": 1, "decoded_token": f"t{t}"}} for t in prompt[1:]]
            return {"choices": [{"prompt_logprobs": rows}]}

        with tempfile.TemporaryDirectory() as td:
            out_path = str(Path(td) / "out.json")
            with contextlib.redirect_stdout(io.StringIO()):
                bpl.dump_prose_loss(
                    fake_post,
                    lambda _dir, _book: book_text,
                    lambda _u, complete=True: {},
                    "http://127.0.0.1:1",
                    td,
                    out_path,
                    cases=[],
                    tf_tokens=4,
                )
            self.assertTrue(Path(out_path).is_file())
            self.assertIn("_tf_moby_dick_16k", json.loads(Path(out_path).read_text(encoding="utf-8")))

        self.assertEqual(len(tokenized_prompts), 2)
        prefix_prompt = tokenized_prompts[0][1]
        cont_prompt = tokenized_prompts[1][1]
        self.assertTrue(prefix_prompt.endswith("A" * 50000))
        self.assertEqual(cont_prompt, "B" * 50000)


if __name__ == "__main__":
    unittest.main()
