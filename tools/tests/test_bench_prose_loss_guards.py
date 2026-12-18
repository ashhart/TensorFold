"""Regression tests for JSON depth, uint32, overflow, shape, and atomic-write guards in bench_prose_loss.py."""
import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_prose_loss as bpl


class BenchProseLossGuardsTests(unittest.TestCase):
    def test_compare_and_tf_file_enforce_iterative_depth_finite_floats_and_unique_keys(self):
        deep_129 = ('{"a":' * 129) + "1" + ("}" * 129)
        deep_ok = json.loads(('{"a":' * 127) + "1" + ("}" * 127))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            valid = root / "valid.json"
            valid.write_text(json.dumps({
                "_meta": deep_ok,
                "_note": ('\\"[' * 100) + '\\\\"' + ("[" * 200),
            }), encoding="utf-8")

            for label, payload in (
                ("deep_129", deep_129),
                ("nan", '{"x": NaN}'),
                ("overflow_float", '{"x": 1e309}'),
                ("dup_key", '{"a": 1, "a": 2}'),
                ("list_root", "[1, 2, 3]"),
            ):
                bad = root / f"{label}.json"
                bad.write_text(payload, encoding="utf-8")
                with self.subTest(compare=label), self.assertRaises(ValueError):
                    bpl.compare_prose_loss(str(bad), str(valid))
                out_json = root / f"out-{label}.json"
                with self.subTest(tf_file=label), self.assertRaises(ValueError):
                    bpl.dump_prose_loss(
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no request")),
                        lambda *_a: "text",
                        lambda *_a, **_k: {},
                        "http://127.0.0.1:1",
                        td,
                        str(out_json),
                        cases=[],
                        tf_file=str(bad),
                    )
                self.assertFalse(out_json.exists())

            with contextlib.redirect_stdout(io.StringIO()):
                rep = bpl.compare_prose_loss(str(valid), str(valid))
            self.assertEqual(rep["mode"], "prose-loss-compare")

    def test_uint32_token_ids_and_extreme_finite_mean_median_guards(self):
        self.assertIsNone(bpl.valid_token_ids([1 << 32]))
        self.assertIsNone(bpl.valid_token_ids([10**400]))
        self.assertIsNone(bpl.valid_token_ids([True]))
        self.assertEqual(bpl.valid_token_ids([0, (1 << 32) - 1]), [0, (1 << 32) - 1])

        max_f = sys.float_info.max
        self.assertEqual(bpl._safe_mean([1e308, 1e308]), 1e308)
        self.assertEqual(bpl._safe_mean([max_f, max_f, max_f]), max_f)
        self.assertEqual(bpl._safe_mean([-max_f, -max_f, -max_f]), -max_f)
        self.assertEqual(bpl._safe_mean([max_f] * 7), max_f)
        self.assertEqual(bpl._safe_median([1e308, 1e308]), 1e308)
        self.assertEqual(bpl._safe_median([max_f, max_f]), max_f)
        self.assertEqual(bpl._safe_median([-max_f, max_f]), 0.0)
        self.assertIsNone(bpl._safe_mean([True, float("nan"), 10**400]))
        self.assertIsNone(bpl._safe_median([False, float("inf"), 10**400]))

        def extreme_post(_url, _body):
            return {
                "choices": [{
                    "prompt_logprobs": [
                        None,
                        {"10": {"logprob": -max_f, "rank": 1, "decoded_token": "a"}},
                        {"11": {"logprob": -max_f, "rank": 1, "decoded_token": "b"}},
                        {"12": {"logprob": -max_f, "rank": 1, "decoded_token": "c"}},
                    ]
                }]
            }

        scored = bpl.score_teacher_forced_continuation(extreme_post, "http://127.0.0.1:1", "m", [1], [10, 11, 12])
        self.assertTrue(math.isfinite(scored["mean_gt_nll"]))
        self.assertEqual(scored["mean_gt_nll"], max_f)
        self.assertIsNone(scored["gt_perplexity"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tf_doc = {
                "_tf_moby_dick_16k": {
                    "prefix_token_count": 1,
                    "prefix_sha256": bpl.sha256_token_ids([1]),
                    "continuation_token_ids": [10, 11, 12],
                    "continuation_sha256": bpl.sha256_token_ids([10, 11, 12]),
                    "steps": [
                        {"gt_token_id": tid, "gt_logprob": -max_f, "top1_token_id": str(tid), "top": {str(tid): -max_f}}
                        for tid in (10, 11, 12)
                    ],
                }
            }
            ref_p, cand_p = root / "ref_max.json", root / "cand_max.json"
            ref_p.write_text(json.dumps(tf_doc), encoding="utf-8")
            cand_p.write_text(json.dumps(tf_doc), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                compared = bpl.compare_prose_loss(str(ref_p), str(cand_p))
            tf_out = compared["teacher_forced"]
            self.assertTrue(tf_out["available"])
            self.assertEqual(tf_out["gt_nll_ref"], max_f)
            self.assertEqual(tf_out["gt_nll_cand"], max_f)
            self.assertEqual(tf_out["gt_nll_delta"], 0.0)
            self.assertIsNone(tf_out["gt_ppl_ref"])
            self.assertIsNone(tf_out["gt_ppl_cand"])
            self.assertIsNone(tf_out["gt_ppl_ratio"])

        with self.assertRaises(ValueError):
            bpl.score_teacher_forced_continuation(extreme_post, "http://127.0.0.1:1", "m", [1 << 32], [10])
        with self.assertRaises(ValueError):
            bpl.score_teacher_forced_continuation(lambda *_a: ["bad"], "http://127.0.0.1:1", "m", [1], [10])
        for bad_url in ("file:///etc/passwd", "http://[::1", "http://acct@127.0.0.1:1"):
            with self.subTest(url=bad_url), self.assertRaises(ValueError):
                bpl.score_teacher_forced_continuation(
                    lambda *_a: (_ for _ in ()).throw(AssertionError("no request")), bad_url, "m", [1], [10]
                )

    def test_dump_prose_loss_guards_paths_malformed_choices_and_writes_atomically(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "dir"
            out_dir.mkdir()
            tf_spec = root / "tf.json"
            tf_spec.write_text(json.dumps({
                "prefix_ids": [1, 2],
                "continuation_ids": [10, 11],
                "note": "[" * 200,
            }), encoding="utf-8")

            for label, out_target in (
                ("dir", str(out_dir)),
                ("missing_parent", str(root / "missing" / "out.json")),
                ("same_as_tf", str(tf_spec)),
            ):
                with self.subTest(out=label), self.assertRaises(ValueError):
                    bpl.dump_prose_loss(
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no request")),
                        lambda *_a: "text",
                        lambda *_a, **_k: {},
                        "http://127.0.0.1:1",
                        td,
                        out_target,
                        cases=[],
                        tf_file=str(tf_spec),
                    )

            out_file = root / "probe.json"
            out_file.write_text("existing-probe\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                bpl.dump_prose_loss(
                    lambda *_a: {"choices": ["bad-choice"]},
                    lambda *_a: "book text",
                    lambda *_a, **_k: {"prompt_tokens": 5, "cached_tokens": 0, "cache_state": "cold", "tokens": 1},
                    "http://127.0.0.1:1",
                    td,
                    str(out_file),
                    cases=[("c1", "book", 0, 10, "q")],
                    tf_file=str(tf_spec),
                )
            self.assertEqual(out_file.read_text(encoding="utf-8"), "existing-probe\n")

            def ok_post(url, body):
                if url.endswith("/v1/chat/completions"):
                    return {
                        "choices": [{
                            "finish_reason": "stop",
                            "message": {"content": "ok"},
                            "logprobs": {"content": [
                                "skip-bad-item",
                                {"token": "ok", "logprob": -0.1, "top_logprobs": ["skip", {"token": "ok", "logprob": -0.1}]},
                            ]},
                        }],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 0}},
                    }
                prompt = body["prompt"]
                rows = [None] + [{str(t): {"logprob": -0.2, "rank": 1, "decoded_token": f"t{t}"}} for t in prompt[1:]]
                return {"choices": [{"prompt_logprobs": rows}]}

            with contextlib.redirect_stdout(io.StringIO()):
                records = bpl.dump_prose_loss(
                    ok_post,
                    lambda *_a: "book text",
                    lambda *_a, **_k: {"prompt_tokens": 5, "cached_tokens": 0, "cache_state": "cold", "tokens": 1},
                    "http://127.0.0.1:1",
                    td,
                    str(out_file),
                    cases=[("c1", "book", 0, 10, "q")],
                    tf_file=str(tf_spec),
                )
            self.assertEqual(len(records["c1"]["steps"]), 1)
            written = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(written["_tf_moby_dick_16k"]["continuation_token_ids"], [10, 11])


if __name__ == "__main__":
    unittest.main()
