"""Regression guards for bench_trace_compare pre-parse depth, iterative compare, and exclusive writes."""
import contextlib
import copy
import errno
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import bench_trace_compare as btc
import bench_trace_slo as slo


def _receipt(*, interrupted=False, row_extra=None):
    row = {
        "index": 0,
        "arrival_s": 0.0,
        "complete": True,
        "error": None,
        "completion": "finished",
        "tokens": 4,
        "token_sha256": "c" * 64,
        "ttft_ms": 10.0,
        "tpot_ms": 2.0,
        "e2e_ms": 20.0,
        "dispatch_lag_ms": 0.5,
    }
    if row_extra:
        row.update(row_extra)
    config = {"slo": slo.thresholds(e2e=100), "client_sha256": "b" * 64}
    summary = slo.summarize([row], 1.0, config["slo"], interrupted)
    return {
        "schema": "tensorfold.trace.v1",
        "identity": {**{k: "fixture" for k in slo.IDENTITY_FIELDS[:-1]}, "ranks": 1},
        "input_sha256": "a" * 64,
        "arrivals_s": [0.0],
        "rows": [row],
        "config": config,
        "workload_sha256": slo.workload_key("a" * 64, [0.0], config),
        "summary": summary,
    }


class BenchTraceCompareHardeningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_read_enforces_preparse_depth_and_allows_bracket_strings(self):
        deep = self.root / "deep.json"
        deep.write_text("[" * 65 + "0" + "]" * 65, encoding="utf-8")
        with (
            mock.patch.object(btc, "loads", side_effect=AssertionError("loads must not run on deep JSON")),
            self.assertRaisesRegex(ValueError, "nesting"),
        ):
            btc.read(deep)

        rec = _receipt()
        brackets = "[" * 200 + '"]' * 200
        rec["identity"]["checkpoint"] = brackets
        rec_path = self.root / "brackets.json"
        rec_path.write_text(json.dumps(rec), encoding="utf-8")
        loaded = btc.read(rec_path)
        self.assertEqual(loaded["identity"]["checkpoint"], brackets)

    def test_same_typed_handles_deep_and_cyclic_containers_without_recursion_error(self):
        deep_a = 1
        deep_b = 1
        for _ in range(1500):
            deep_a = [deep_a]
            deep_b = [deep_b]
        self.assertTrue(btc._same_typed(deep_a, deep_b))

        cyc_a = []
        cyc_b = []
        cyc_a.append(cyc_a)
        cyc_b.append(cyc_b)
        self.assertTrue(btc._same_typed(cyc_a, cyc_b))

    def test_verify_rejects_oversized_or_invalid_tokens_even_when_interrupted_and_strict_bool_flag(self):
        rec_int = _receipt(interrupted=True)
        rec_int["rows"][0]["tokens"] = 10**400
        with self.assertRaisesRegex(ValueError, "token count"):
            btc.verify(rec_int)

        for bad_tok in (10**400, True, -3, 1.5, "4"):
            with self.subTest(tokens=bad_tok):
                rec_fail = _receipt(row_extra={"complete": False, "error": "stream_incomplete", "tokens": None})
                rec_fail["rows"][0]["tokens"] = bad_tok
                with self.assertRaisesRegex(ValueError, "token count"):
                    btc.verify(rec_fail)

        rec = _receipt()
        for bad_flag in ("no", 1, 0, None):
            with self.subTest(require_tokens=bad_flag), self.assertRaisesRegex(ValueError, "boolean"):
                btc.compare(rec, copy.deepcopy(rec), require_tokens=bad_flag)

    def test_main_atomic_output_refuses_overwrite_and_input_alias(self):
        rec = _receipt()
        base_p = self.root / "base.json"
        cand_p = self.root / "cand.json"
        out_p = self.root / "cmp.json"
        base_p.write_text(json.dumps(rec), encoding="utf-8")
        cand_p.write_text(json.dumps(rec), encoding="utf-8")

        with (
            mock.patch.object(btc, "read", side_effect=AssertionError("read must not run on alias output")),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(btc.main([str(base_p), str(cand_p), "--output", str(base_p)]), 2)

        self.assertEqual(btc.main([str(base_p), str(cand_p), "--output", str(out_p)]), 0)
        parsed = json.loads(out_p.read_text(encoding="utf-8"))
        self.assertEqual(parsed["schema"], "tensorfold.trace_comparison.v1")
        self.assertEqual(list(self.root.glob(".*.tmp")), [])

        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(btc.main([str(base_p), str(cand_p), "--output", str(out_p)]), 2)

    def test_exclusive_publication_fails_closed_without_exposing_partial_target(self):
        real_open = os.open

        def reject_target_open(forbidden):
            def guarded(path, *args, **kwargs):
                if Path(path) == forbidden:
                    raise AssertionError("os.open must not create published target directly")
                return real_open(path, *args, **kwargs)
            return guarded

        rec = _receipt()
        base_p = self.root / "base.json"
        cand_p = self.root / "cand.json"
        base_p.write_text(json.dumps(rec), encoding="utf-8")
        cand_p.write_text(json.dumps(rec), encoding="utf-8")

        raced = self.root / "raced.json"
        sentinel = b'{"existing":true}\n'
        raced.write_bytes(sentinel)

        with (
            mock.patch.object(Path, "exists", return_value=False),
            mock.patch.object(Path, "is_symlink", return_value=False),
            mock.patch.object(os, "open", side_effect=reject_target_open(raced)),
            mock.patch.object(os, "replace", side_effect=AssertionError("os.replace is not exclusive")),
            self.assertRaises(FileExistsError),
        ):
            btc._write_exclusive_atomic(raced, b'{"overwrite":true}\n')
        self.assertEqual(raced.read_bytes(), sentinel)
        self.assertEqual(list(self.root.glob(".*.tmp")), [])

        fresh = self.root / "fallback.json"
        with (
            mock.patch.object(os, "link", side_effect=OSError(errno.EOPNOTSUPP, "hardlinks unsupported")),
            mock.patch.object(os, "open", side_effect=reject_target_open(fresh)),
            mock.patch.object(os, "replace", side_effect=AssertionError("os.replace is not exclusive")),
            self.assertRaises(OSError),
        ):
            btc._write_exclusive_atomic(fresh, b'{"created":true}\n')
        self.assertFalse(fresh.exists())
        self.assertEqual(list(self.root.glob(".*.tmp")), [])

        with (
            mock.patch.object(os, "link", side_effect=OSError(errno.EOPNOTSUPP, "hardlinks unsupported")),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(btc.main([str(base_p), str(cand_p), "--output", str(fresh)]), 2)
        self.assertFalse(fresh.exists())
        self.assertEqual(list(self.root.glob(".*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
