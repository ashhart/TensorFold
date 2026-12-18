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

    def test_finite_num_and_logprob_guards_handle_oversized_and_positive_values(self) -> None:
        self.assertIsNone(bpl.finite_num(10**400))
        self.assertIsNone(bpl.finite_num(-(10**400)))
        self.assertIsNone(bpl.finite_num(True))
        res = bpl._cond_intersection_step({"1": 1000.0, "2": -0.1}, {"1": 1000.0, "2": -0.1})
        self.assertIsNotNone(res["kl"])
        self.assertAlmostEqual(res["kl"], 0.0, places=12)
        huge_int = bpl._cond_intersection_step({"1": -0.1, "2": -(10**400)}, {"1": -0.1, "2": -(10**400)})
        self.assertIsNotNone(huge_int["kl"])
        self.assertAlmostEqual(huge_int["kl"], 0.0, places=12)
        non_dict = bpl._cond_intersection_step([], {})
        self.assertIsNone(non_dict["kl"])

    def test_teacher_forced_rank_precedence_and_extreme_nll_perplexity(self) -> None:
        def fake_post(_url, _body):
            return {
                "choices": [{
                    "prompt_logprobs": [
                        None,
                        {
                            "10": {"logprob": -0.5, "rank": 1, "decoded_token": "ten"},
                            "20": {"logprob": -0.1, "rank": 2, "decoded_token": "twenty"},
                            "30": {"logprob": -0.05, "rank": True, "decoded_token": "thirty"},
                        },
                    ]
                }]
            }

        scored = bpl.score_teacher_forced_continuation(fake_post, "http://127.0.0.1:1", "m", [1], [10])
        self.assertEqual(scored["steps"][0]["top1_token_id"], "10")

        def extreme_post(_url, _body):
            return {
                "choices": [{
                    "prompt_logprobs": [
                        None,
                        {"10": {"logprob": -1000.0, "rank": 1, "decoded_token": "ten"}},
                    ]
                }]
            }

        extreme = bpl.score_teacher_forced_continuation(extreme_post, "http://127.0.0.1:1", "m", [1], [10])
        self.assertEqual(extreme["mean_gt_nll"], 1000.0)
        self.assertIsNone(extreme["gt_perplexity"])

        def positive_post(_url, _body):
            return {
                "choices": [{
                    "prompt_logprobs": [
                        None,
                        {"10": {"logprob": 1000.0, "rank": 1, "decoded_token": "ten"}},
                    ]
                }]
            }

        with self.assertRaises(ValueError):
            bpl.score_teacher_forced_continuation(positive_post, "http://127.0.0.1:1", "m", [1], [10])

    def test_compare_prose_loss_guards_malformed_steps_bool_ids_and_extreme_tf_nll(self) -> None:
        seq_bool = bpl._compare_sequences(
            {"steps": [{"token": "a"}], "token_ids": [True], "text": "a", "reasoning": ""},
            {"steps": [{"token": "a"}], "token_ids": [1], "text": "a", "reasoning": ""},
        )
        self.assertFalse(seq_bool["identical"])
        seq_bad = bpl._compare_sequences({"steps": ["bad"]}, {"steps": [{"token": "a"}]})
        self.assertFalse(seq_bad["identical"])

        with tempfile.TemporaryDirectory() as td:
            p1, p2 = Path(td) / "ref.json", Path(td) / "cand.json"
            tf = {
                "prefix_token_count": 2,
                "prefix_sha256": bpl.sha256_token_ids([1, 2]),
                "continuation_token_ids": [10],
                "continuation_sha256": bpl.sha256_token_ids([10]),
                "steps": [{"gt_token_id": 10, "gt_logprob": -1000.0, "top1_token_id": "10", "top": {"10": -1000.0}}],
            }
            doc = {
                "case_bad": {"prompt_tokens": 8, "steps": [{"token": None, "top": [1, 2]}]},
                "_tf_moby_dick_16k": tf,
            }
            p1.write_text(json.dumps(doc), encoding="utf-8")
            p2.write_text(json.dumps(doc), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                report = bpl.compare_prose_loss(str(p1), str(p2))
            self.assertEqual(report["chapters"]["top1_agree"], 0)
            self.assertTrue(report["teacher_forced"]["available"])
            self.assertIsNone(report["teacher_forced"]["gt_ppl_ref"])
            self.assertIsNone(report["teacher_forced"]["gt_ppl_ratio"])

            pos_doc = json.loads(json.dumps(doc))
            pos_doc["_tf_moby_dick_16k"]["steps"][0]["gt_logprob"] = 1000.0
            p1.write_text(json.dumps(pos_doc), encoding="utf-8")
            p2.write_text(json.dumps(pos_doc), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                pos_report = bpl.compare_prose_loss(str(p1), str(p2))
            self.assertFalse(pos_report["teacher_forced"]["available"])
            self.assertEqual(pos_report["teacher_forced"]["reason"], "invalid_gt_logprob")


if __name__ == "__main__":
    unittest.main()
