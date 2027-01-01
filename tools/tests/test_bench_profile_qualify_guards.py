"""Regression guards for bench_profile_qualify JSON depth, URL, exit, and file checks."""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import bench_profile_qualify as qualify
from bench_profile_guards import Verdict, failure_pairs, private_problem


class BenchProfileQualifyGuardsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_load_receipt_and_run_reject_deep_and_non_finite_json_while_allowing_bracket_strings(self):
        deep_file = self.root / "deep.json"
        deep_file.write_text("[" * 130 + "0" + "]" * 130, encoding="utf-8")
        verdict = Verdict()
        self.assertIsNone(qualify.load_receipt(deep_file, "conformance", "stable-conformance", verdict))
        self.assertTrue(failure_pairs(verdict))

        for label, payload in (("nan", '{"x": NaN}'), ("inf", '{"x": Infinity}'), ("ovf", '{"x": 1e309}')):
            with self.subTest(label=label):
                bad = self.root / f"{label}.json"
                bad.write_text(payload, encoding="utf-8")
                v = Verdict()
                self.assertIsNone(qualify.load_receipt(bad, "conformance", label, v))
                self.assertTrue(failure_pairs(v))

        ok_file = self.root / "ok.json"
        ok_file.write_text(json.dumps({"note": "[" * 200 + '"]' * 200}), encoding="utf-8")
        v_ok = Verdict()
        parsed = qualify.load_receipt(ok_file, "conformance", "ok", v_ok)
        self.assertIsInstance(parsed, dict)
        self.assertEqual(failure_pairs(v_ok), [])

        bad_profile = self.root / "bad-profile.json"
        bad_profile.write_text('{"name": "p", "v": ' + "[" * 130 + "0" + "]" * 130 + "}", encoding="utf-8")
        args = SimpleNamespace(profile_json=str(bad_profile), out_dir=str(self.root / "out"))
        with self.assertRaises(SystemExit):
            qualify.run(args)

    def test_private_problem_catches_an_ipv4_with_a_zero_padded_octet(self):
        cases = ((("192", "168", "001", "7"), True), (("10", "0", "0", "05"), True),
                 (("13", "3", "1", "008"), False), (("127", "0", "0", "1"), False), (("999", "1", "1", "1"), False))
        for octets, private in cases:
            with self.subTest(octets):
                problem = private_problem([("note", "served from " + ".".join(octets))])
                self.assertEqual(problem is not None, private)

    def test_endpoint_problems_rejects_malformed_urls_and_detects_canonical_duplicates(self):
        for bad_url in (
            "http://127.0.0.1:8080 extra",
            "http://127.0.0.1:8080\nnewline",
            "http://user:pass@127.0.0.1:8080",
            "http://127.0.0.1:99999",
            "http://127.0.0.1:0",
            "http://:8080",
            "http://127.0.0.1:8080?x=1",
            "http://[::1",
            "http://[::1]extra:8080",
            "http://bad\u2100host:8080",
        ):
            with self.subTest(bad_url=bad_url):
                args = SimpleNamespace(
                    stable_url=bad_url,
                    stable_fresh_url="http://127.0.0.1:8081",
                    candidate_url="http://127.0.0.1:8082",
                    candidate_fresh_url="http://127.0.0.1:8083",
                )
                problems, broken = qualify.endpoint_problems(args)
                self.assertTrue(any("not an http(s) URL" in p for p in problems), problems)
                self.assertIn("stable", broken)

        ipv6_ok = SimpleNamespace(
            stable_url="http://[::1]:8080",
            stable_fresh_url="http://[::1]:8081",
            candidate_url="http://[::1]:8082",
            candidate_fresh_url="http://[::1]:8083",
        )
        self.assertEqual(qualify.endpoint_problems(ipv6_ok), ([], set()))

        dup_cases = (
            ("HTTP://127.0.0.1:8080", "http://127.0.0.1:8080/"),
            ("http://LOCALHOST:80", "http://localhost"),
            ("https://127.0.0.1:443/", "HTTPS://127.0.0.1"),
            ("HTTP://[::1]:80/", "http://[::1]"),
        )
        for u1, u2 in dup_cases:
            with self.subTest(u1=u1, u2=u2):
                args = SimpleNamespace(
                    stable_url=u1,
                    stable_fresh_url=u2,
                    candidate_url="http://127.0.0.1:8082",
                    candidate_fresh_url="http://127.0.0.1:8083",
                )
                problems, broken = qualify.endpoint_problems(args)
                self.assertTrue(any("same endpoint" in p for p in problems), problems)
                self.assertIn("stable", broken)

    def test_produce_accepts_zero_and_none_system_exit(self):
        log = self.root / "producer.log"
        self.assertIsNone(qualify.produce("ok0", log, lambda: sys.exit(0)))
        self.assertIsNone(qualify.produce("oknone", log, lambda: sys.exit(None)))
        err = qualify.produce("fail2", log, lambda: sys.exit(2))
        self.assertIsNotNone(err)
        self.assertIn("exited with 2", err)

        a = self.root / "a.json"
        c = self.root / "c.json"
        a.write_text("{}", encoding="utf-8")
        c.write_text("{}", encoding="utf-8")
        self.assertTrue(qualify.same_file(a, a))
        self.assertFalse(qualify.same_file(a, c))

    def test_same_file_catches_hardlinks(self):
        a = self.root / "a.json"
        b = self.root / "b.json"
        a.write_text("{}", encoding="utf-8")
        try:
            os.link(a, b)
        except (OSError, NotImplementedError, AttributeError) as exc:
            self.skipTest(f"hardlinks unavailable: {exc}")
        self.assertTrue(qualify.same_file(a, b))

    def test_run_binds_producers_to_captured_profile_snapshot_and_verifies_receipt_profile(self):
        orig_profile = {"name": "qwen-orig", "backend": "cuda", "checkpoint": "Org/Model@rev"}
        mutated_profile = {"name": "qwen-mutated", "backend": "cuda", "checkpoint": "Org/Model@other"}
        orig_bytes = json.dumps(orig_profile, sort_keys=True).encode("utf-8")
        profile_path = self.root / "profile.json"
        profile_path.write_bytes(orig_bytes)
        out_dir = self.root / "run-out"
        seen_paths = []
        seen_bytes = []

        def fake_conformance(argv):
            snap = Path(argv[0])
            seen_paths.append(snap)
            seen_bytes.append(snap.read_bytes())
            if len(seen_paths) == 1:
                profile_path.write_text(json.dumps(mutated_profile), encoding="utf-8")
            out_path = Path(argv[argv.index("--output") + 1])
            out_path.write_text(json.dumps({"profile": json.loads(snap.read_text(encoding="utf-8"))}), encoding="utf-8")

        def fake_concurrent():
            out_path = Path(sys.argv[sys.argv.index("--output") + 1])
            out_path.write_text(json.dumps([]), encoding="utf-8")

        args = SimpleNamespace(
            profile_json=str(profile_path), family="qwen3_5", backend="cuda",
            checkpoint="Org/Model@rev", switch="TF_X=1",
            stable_url="http://127.0.0.1:8080", stable_fresh_url="http://127.0.0.1:8081",
            candidate_url="http://127.0.0.1:8082", candidate_fresh_url="http://127.0.0.1:8083",
            out_dir=str(out_dir), model=None, tokens=8, reps=1, stream=False, fixture=True,
        )
        with (
            mock.patch.object(qualify.conformance, "main", side_effect=fake_conformance),
            mock.patch.object(qualify.bench_concurrent, "main", side_effect=fake_concurrent),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            qualify.run(args)
        self.assertEqual(len(seen_paths), 2)
        self.assertTrue(all(p != profile_path for p in seen_paths))
        self.assertEqual(seen_bytes, [orig_bytes, orig_bytes])
        self.assertEqual(list(out_dir.glob(".profile-*.json")), [])
        verdict = json.loads((out_dir / "qualification.json").read_text(encoding="utf-8"))
        self.assertEqual(verdict["profile_sha256"], hashlib.sha256(orig_bytes).hexdigest())
        self.assertFalse(any("receipt profile differs" in f for f in verdict["failures"]))

        profile_path.write_bytes(orig_bytes)
        out_bad = self.root / "run-bad"

        def tampered_conformance(argv):
            out_path = Path(argv[argv.index("--output") + 1])
            out_path.write_text(json.dumps({"profile": mutated_profile}), encoding="utf-8")

        args_bad = SimpleNamespace(**{**vars(args), "out_dir": str(out_bad)})
        with (
            mock.patch.object(qualify.conformance, "main", side_effect=tampered_conformance),
            mock.patch.object(qualify.bench_concurrent, "main", side_effect=fake_concurrent),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            code = qualify.run(args_bad)
        self.assertEqual(code, 1)
        bad_verdict = json.loads((out_bad / "qualification.json").read_text(encoding="utf-8"))
        self.assertTrue(any("receipt profile differs from captured --profile-json" in f for f in bad_verdict["failures"]))

    def test_metadata_and_profile_reject_lossy_switches_and_serve_flags(self):
        import bench_profile_exactness as exactness
        from bench_profile_guards import Verdict

        for bad_switch in ("--kv-cache fp8", "--allow-lossy", "TF_NEMOCHONK_MOE_COMPACT=1", "TF_TEST_LOSSY=1"):
            with self.subTest(switch=bad_switch):
                v = Verdict()
                exactness.metadata_check(
                    {"family": "qwen3_5", "backend": "cuda", "checkpoint": "Org/Model@rev", "switch": bad_switch}, v
                )
                self.assertTrue(v.failures, f"expected refusal for {bad_switch}")

        v = Verdict()
        exactness.arm_binding(
            {"family": "qwen3_5", "backend": "cuda", "checkpoint": "Org/Model@rev", "switch": "TF_X=1"},
            {"family": "qwen3_5 on CUDA", "checkpoint": "Org/Model@rev", "levels": [1, 2, 4],
             "serve": ["--kv-cache", "fp8"]},
            "candidate",
            v,
        )
        self.assertTrue(any("refused --kv-cache" in f for f in v.failures), v.failures)


if __name__ == "__main__":
    unittest.main()
