"""Regression tests for fixture depth, URL, typed comparison, and write guards in bench_qwen4_tfq_ultra.py."""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_qwen4_tfq_ultra as ultra


def _case(name: str, input_tokens: int = 2, output_ids=None) -> dict:
    return {
        "name": name,
        "kind": "chat",
        "prompt": f"prompt {name}",
        "input_tokens": input_tokens,
        "output_ids": [10, 20] if output_ids is None else output_ids,
    }


def _sha(ids) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()


class BenchQwen4TfqUltraGuardsTests(unittest.TestCase):
    def test_load_fixture_rejects_deep_json_non_finite_dup_keys_and_bad_cases(self):
        deep = ('{"a":' * 140) + "1" + ("}" * 140)
        dup = '{"checkpoint": "ckpt", "checkpoint": "ckpt2", "cases": []}'
        nan_doc = '{"checkpoint": "ckpt", "x": NaN, "cases": []}'
        inf_doc = '{"checkpoint": "ckpt", "x": 1e309, "cases": []}'
        for raw in (deep, dup, nan_doc, inf_doc, "[]"):
            with self.subTest(head=raw[:28]), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "fixture.json"
                path.write_text(raw, encoding="utf-8")
                with self.assertRaises(ValueError):
                    ultra._load_fixture(path)

        bad_docs = (
            {"checkpoint": "ckpt", "cases": [_case("a"), _case("b")]},
            {"checkpoint": "ckpt", "cases": [_case("a"), _case("a"), _case("c")]},
            {"checkpoint": "ckpt", "cases": [_case("a", input_tokens=True), _case("b"), _case("c")]},
            {"checkpoint": "ckpt", "cases": [_case("a", output_ids=[True, 1]), _case("b"), _case("c")]},
            {"checkpoint": "ckpt", "cases": [_case("a", output_ids=[-1]), _case("b"), _case("c")]},
        )
        for doc in bad_docs:
            with self.subTest(doc=doc["cases"][0]), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "fixture.json"
                path.write_text(json.dumps(doc), encoding="utf-8")
                with self.assertRaises(ValueError):
                    ultra._load_fixture(path)

        valid_doc = {
            "checkpoint": "ckpt",
            "note": "[" * 200,
            "cases": [_case("a"), _case("b"), _case("c")],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.json"
            path.write_text(json.dumps(valid_doc), encoding="utf-8")
            loaded = ultra._load_fixture(path)
        self.assertEqual(loaded["checkpoint"], "ckpt")
        self.assertEqual(len(loaded["note"]), 200)

    def test_measure_guards_bool_counts_missing_runs_unexpected_prompts_and_overlap(self):
        cases = [_case("c1", input_tokens=2, output_ids=[1, 2]), _case("c2", input_tokens=2, output_ids=[3, 4])]
        good_runs = [
            {
                "prompt": "c1", "complete": True, "tokens": 2, "prompt_tokens": 2, "cached_tokens": 1,
                "token_sha256": _sha([1, 2]), "decode_tps": 10.0, "first": 1.0, "last": 2.0,
            },
            {
                "prompt": "c2", "complete": True, "tokens": 2, "prompt_tokens": 2, "cached_tokens": 1,
                "token_sha256": _sha([3, 4]), "decode_tps": 10.0, "first": 1.1, "last": 2.1,
            },
        ]
        with (
            mock.patch.object(ultra.bench, "together", return_value=good_runs),
            mock.patch.object(ultra.bench, "aggregates", return_value={"steady_overlap_s": 0.5}),
        ):
            self.assertTrue(ultra.measure("http://127.0.0.1:8080", "m", cases, True)["passed"])

        bool_cached = [dict(good_runs[0], cached_tokens=True), good_runs[1]]
        with (
            mock.patch.object(ultra.bench, "together", return_value=bool_cached),
            mock.patch.object(ultra.bench, "aggregates", return_value={"steady_overlap_s": 0.5}),
        ):
            self.assertFalse(ultra.measure("http://127.0.0.1:8080", "m", cases, True)["passed"])

        for bad_overlap in (True, float("inf"), float("nan"), 0.0):
            with (
                self.subTest(overlap=bad_overlap),
                mock.patch.object(ultra.bench, "together", return_value=good_runs),
                mock.patch.object(ultra.bench, "aggregates", return_value={"steady_overlap_s": bad_overlap}),
            ):
                self.assertFalse(ultra.measure("http://127.0.0.1:8080", "m", cases, True)["passed"])

        with (
            mock.patch.object(ultra.bench, "together", return_value=[]),
            mock.patch.object(ultra.bench, "aggregates", return_value={"steady_overlap_s": 0.5}),
        ):
            self.assertFalse(ultra.measure("http://127.0.0.1:8080", "m", cases, False)["passed"])

        with (
            mock.patch.object(ultra.bench, "together", return_value=[dict(good_runs[0], prompt="unknown")]),
            mock.patch.object(ultra.bench, "aggregates", return_value={}),
            self.assertRaises(ValueError),
        ):
            ultra.measure("http://127.0.0.1:8080", "m", cases, False)

    def test_cli_validates_url_model_and_atomic_write_preserves_existing_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "fixture.json"
            fixture.write_text(json.dumps({"checkpoint": "c", "cases": [_case("a"), _case("b"), _case("c")]}))
            out = Path(tmp) / "receipt.json"
            for argv in (
                ["file:///etc/hosts", "m", "--output", str(out), "--fixture", str(fixture)],
                ["http://127.0.0.1:8080?x=1", "m", "--output", str(out), "--fixture", str(fixture)],
                ["http://127.0.0.1:8080", "   ", "--output", str(out), "--fixture", str(fixture)],
            ):
                with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    ultra.main(argv)
                self.assertEqual(caught.exception.code, 2)

            original = '{"passed": true}\n'
            out.write_text(original, encoding="utf-8")
            with self.assertRaises(ValueError):
                ultra._write_json_atomic(out, {"bad": float("nan")})
            self.assertEqual(out.read_text(encoding="utf-8"), original)
            self.assertEqual(list(Path(tmp).glob(".tfq-ultra-*")), [])


if __name__ == "__main__":
    unittest.main()
