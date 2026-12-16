"""Regression tests for JSON depth, type/overflow, URL, and atomic write guards in bench_openai_ordered.py."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "mtp2485"))
import bench_openai_ordered


def _valid_rows():
    digest_a = "0" * 64
    digest_b = "a" * 64
    rows = []
    for prompt in ("fibonacci-raw", "gpu-chat-no-think"):
        for temp in (0.0, 1.0):
            rows.append({
                "prompt": prompt,
                "temperature": temp,
                "decode_tps_median": 50.0,
                "decode_tps_all": [49.0, 50.0, 51.0],
                "ttft_s_median": 0.1,
                "evidence": [
                    {"output_sha256": digest_a},
                    {"output_sha256": digest_b},
                    {"output_sha256": digest_a},
                ],
            })
    return rows


class BenchOpenaiOrderedGuardsTests(unittest.TestCase):
    def test_read_hashes_guards_depth_non_finite_duplicate_keys_and_shapes(self):
        deep = "[" * 140 + "]" * 140
        dup = json.dumps(_valid_rows()).replace('"prompt": "fibonacci-raw"', '"prompt": "a", "prompt": "fibonacci-raw"', 1)
        nan_doc = json.dumps(_valid_rows()).replace("50.0", "NaN", 1)
        inf_doc = json.dumps(_valid_rows()).replace("50.0", "1e309", 1)
        non_list = '{"rows": []}'
        non_dict_row = json.dumps(["not-a-row"])
        non_dict_evidence = _valid_rows()
        non_dict_evidence[0]["evidence"][0] = "bad-entry"
        bool_temp = _valid_rows()
        bool_temp[0]["temperature"] = False
        bool_temp[1]["temperature"] = True
        huge_temp = _valid_rows()
        huge_temp[0]["temperature"] = 10**400
        bad_prompt = _valid_rows()
        bad_prompt[0]["prompt"] = ["list-prompt"]

        for label, raw in (
            ("deep", deep),
            ("dup", dup),
            ("nan", nan_doc),
            ("inf", inf_doc),
            ("non_list", non_list),
            ("non_dict_row", non_dict_row),
            ("non_dict_evidence", json.dumps(non_dict_evidence)),
            ("bool_temp", json.dumps(bool_temp)),
            ("huge_temp", json.dumps(huge_temp)),
            ("bad_prompt", json.dumps(bad_prompt)),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "report.json"
                path.write_text(raw, encoding="utf-8")
                with self.assertRaises(ValueError):
                    bench_openai_ordered.read_hashes(path)

        valid = _valid_rows()
        valid[0]["thinking"] = "[" * 200
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "valid.json"
            path.write_text(json.dumps(valid), encoding="utf-8")
            data, parsed = bench_openai_ordered.read_hashes(path)
        self.assertEqual(len(data), 4)
        self.assertEqual(set(parsed), bench_openai_ordered.EXPECTED_KEYS)

    def test_start_variant_and_run_client_validate_types_labels_and_urls(self):
        with mock.patch.object(bench_openai_ordered.rr, "start_server") as start_mock:
            for args in (
                ("../escape", Path("bin"), False, False, {}),
                ("ok", Path("bin"), 1, False, {}),
                ("ok", Path("bin"), True, "yes", {}),
                ("ok", Path("bin"), False, False, "not-a-dict"),
            ):
                with self.subTest(args=args), self.assertRaises(ValueError):
                    bench_openai_ordered.start_variant(*args)
            start_mock.assert_not_called()

        with mock.patch.object(bench_openai_ordered.subprocess, "Popen") as popen_mock:
            for label, url in (
                ("../bad", "http://127.0.0.1:8080"),
                ("bad\nlabel", "http://127.0.0.1:8080"),
                ("ok", "file:///etc/hosts"),
                ("ok", "http://[::1"),
                ("ok", "http://127.0.0.1:99999"),
                ("ok", "http://127.0.0.1:8080?q=1"),
            ):
                with self.subTest(label=label, url=url), self.assertRaises(ValueError):
                    bench_openai_ordered.run_client(label, url)
            popen_mock.assert_not_called()

    def test_decode_row_and_atomic_write_guard_non_finite_values(self):
        valid = _valid_rows()[0]
        parsed = bench_openai_ordered._decode_row(valid)
        self.assertEqual(parsed["decode_tps_median"], 50.0)

        for field, bad_val in (
            ("decode_tps_median", True),
            ("decode_tps_median", 10**400),
            ("ttft_s_median", float("nan")),
            ("decode_tps_all", [1.0, float("inf")]),
            ("decode_tps_all", []),
        ):
            bad = dict(valid, **{field: bad_val})
            with self.subTest(field=field, bad_val=bad_val), self.assertRaises(ValueError):
                bench_openai_ordered._decode_row(bad)

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "bench_openai_ordered.json"
            original = '{"hashes_equal": true}\n'
            target.write_text(original, encoding="utf-8")
            with self.assertRaises(ValueError):
                bench_openai_ordered._write_json_atomic(target, {"bad": float("nan")})
            self.assertEqual(target.read_text(encoding="utf-8"), original)
            self.assertEqual(list(Path(tmp).glob(".bench-openai-ordered-*")), [])


if __name__ == "__main__":
    unittest.main()
