"""The qualification CLI: its file handling, its exit codes, and one live run over four fake servers."""
import contextlib
import io
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.request

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_concurrent  # noqa: E402
import bench_openai  # noqa: E402
import bench_profile_qualify as qualify  # noqa: E402
from bench_profile_verify import verify_bundle  # noqa: E402
import conformance  # noqa: E402
import fake_served_api  # noqa: E402
from fake_served_api import batch, fake  # noqa: E402
from fake_profile_receipts import (MALFORMED, META, PROFILE, clean_bundle, conformance_receipt,  # noqa: E402
                                   concurrent_receipt, full_bundle, sha, solo_receipt)

REVERSE_DNS = None


def setUpModule():
    """A loopback fixture needs no reverse lookup, and on a host without DNS one costs about 35 seconds."""
    global REVERSE_DNS
    REVERSE_DNS = mock.patch.object(socket, "getfqdn", lambda *_: "localhost")
    REVERSE_DNS.start()


def tearDownModule():
    """Restore the resolver these tests stubbed out."""
    if REVERSE_DNS is not None:
        REVERSE_DNS.stop()


class CommandLineTests(unittest.TestCase):
    """The CLI's file handling, its exit codes and the receipt bench_openai writes."""

    def write(self, folder: Path, name: str, payload) -> str:
        path = folder / f"{name}.json"
        path.write_text(json.dumps(payload))
        return str(path)

    def files(self, folder: Path, receipts: dict) -> list:
        """The verify arguments for one receipt set, written into ``folder``."""
        argv = ["verify", "--family", "qwen3_5", "--backend", "cuda", "--checkpoint", "Org/Model@rev",
                "--switch", "TF_QWEN_KV_PAGES=256"]
        for name, payload in receipts.items():
            argv += [f"--{name.replace('_', '-')}", self.write(folder, name.replace("_", "-"), payload)]
        return argv

    def test_missing_unreadable_and_half_pairs_are_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            broken = folder / "broken.json"
            broken.write_text("{")
            absent = folder / "absent.json"
            out = folder / "verdict.json"
            with contextlib.redirect_stderr(io.StringIO()) as errors, contextlib.redirect_stdout(io.StringIO()):
                code = qualify.main(self.files(folder, clean_bundle()) + ["--output", str(out)])
            self.assertEqual(code, 0, errors.getvalue())
            verdict = json.loads(out.read_text())
            self.assertTrue(verdict["passed"])
            self.assertEqual((verdict["fast_exact_enabled"], verdict["device_qualified"]), (False, False))
            self.assertEqual(sorted(verdict["receipts"]), ["candidate_concurrent", "candidate_conformance",
                                                           "stable_concurrent", "stable_conformance"])
            self.assertNotIn("Users", json.dumps(verdict))  # a verdict names bytes, not local paths
            readable = {"stable-conformance": str(absent), "candidate-conformance": str(absent),
                        "stable-concurrent": str(absent), "candidate-concurrent": str(broken),
                        "stable-solo": str(broken)}
            argv = ["verify", "--family", "qwen3_5", "--backend", "cuda", "--checkpoint", "Org/Model@rev",
                    "--switch", "TF_QWEN_KV_PAGES=256"]
            for name, path in readable.items():
                argv += [f"--{name}", path]
            with contextlib.redirect_stderr(io.StringIO()) as errors, contextlib.redirect_stdout(io.StringIO()):
                code = qualify.main(argv)
            self.assertEqual(code, 1)
            text = errors.getvalue()
            self.assertIn("stable-conformance: cannot read the receipt", text)
            self.assertIn("candidate-conformance: cannot read the receipt", text)
            self.assertIn("candidate-concurrent: the receipt is not valid JSON", text)
            self.assertIn("pass both --stable-solo and --candidate-solo", text)
            self.assertTrue(text.startswith("FAIL:"), text)

    def test_malformed_receipts_are_refused_by_the_cli_and_never_raise(self):
        for why, mutate in MALFORMED.items():
            with self.subTest(why=why), tempfile.TemporaryDirectory() as tmp:
                folder, out = Path(tmp), Path(tmp) / "verdict.json"
                receipts = full_bundle()
                mutate(receipts)
                with contextlib.redirect_stderr(io.StringIO()) as errors, \
                        contextlib.redirect_stdout(io.StringIO()):
                    code = qualify.main(self.files(folder, receipts) + ["--output", str(out)])
                self.assertEqual(code, 1)
                self.assertTrue(errors.getvalue().startswith("FAIL:"), errors.getvalue())
                self.assertFalse(json.loads(out.read_text())["passed"])

    def test_one_file_for_both_arms_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shared = self.write(folder, "conformance", conformance_receipt())
            argv = ["verify", "--family", "qwen3_5", "--backend", "cuda", "--checkpoint", "Org/Model@rev",
                    "--switch", "TF_QWEN_KV_PAGES=256", "--stable-conformance", shared,
                    "--candidate-conformance", shared,
                    "--stable-concurrent", self.write(folder, "s", concurrent_receipt()),
                    "--candidate-concurrent", self.write(folder, "c", concurrent_receipt())]
            with contextlib.redirect_stderr(io.StringIO()) as errors, contextlib.redirect_stdout(io.StringIO()):
                code = qualify.main(argv)
        self.assertEqual(code, 1)
        self.assertIn("--stable-conformance and --candidate-conformance name the same file", errors.getvalue())

    def test_a_tampered_receipt_is_refused_by_the_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            receipts = clean_bundle()
            receipts["candidate_concurrent"] = concurrent_receipt(tps=99.0)
            with contextlib.redirect_stderr(io.StringIO()) as errors, contextlib.redirect_stdout(io.StringIO()):
                code = qualify.main(self.files(folder, receipts))
        self.assertEqual(code, 1)
        self.assertIn("is worse than stable", errors.getvalue())

    def test_a_broken_endpoint_keeps_every_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, out = Path(tmp), Path(tmp) / "run"
            path = folder / "profile.json"
            path.write_text(PROFILE.read_text())
            argv = ["run", "--profile-json", str(path), "--family", "qwen3_5", "--backend", "cuda",
                    "--checkpoint", "Qwen 3.5/3.8 27B NVFP4", "--switch", "TF_QWEN_KV_PAGES=256",
                    "--stable-url", "not-a-url", "--stable-fresh-url", "not-a-fresh-url",
                    "--candidate-url", "not-a-url-either", "--candidate-fresh-url", "nor-this-one",
                    "--out-dir", str(out)]
            with contextlib.redirect_stderr(io.StringIO()) as errors, contextlib.redirect_stdout(io.StringIO()):
                code = qualify.main(argv)
            verdict = json.loads((out / "qualification.json").read_text())
        text = errors.getvalue()
        self.assertEqual(code, 1)
        self.assertIn("--stable-url is not an http(s) URL", text)
        self.assertIn("stable-conformance: cannot read the receipt", text)  # a skipped producer still names its file
        self.assertNotIn("not-a-url", text + json.dumps(verdict))  # an invalid endpoint is not echoed
        grouped = [f"{check}: {failure}" for check, group in verdict["checks"].items()
                   for failure in group["failures"]]
        self.assertEqual(sorted(grouped), sorted(verdict["failures"]))  # nothing is dropped from the flat list

    def test_null_optional_receipt_files_fail_closed(self):
        for check in ("solo", "resumed"):
            with self.subTest(check=check), tempfile.TemporaryDirectory() as tmp:
                folder, out = Path(tmp), Path(tmp) / "verdict.json"
                receipts = clean_bundle()
                receipts[f"stable_{check}"] = None
                receipts[f"candidate_{check}"] = None
                with contextlib.redirect_stderr(io.StringIO()) as errors, contextlib.redirect_stdout(io.StringIO()):
                    code = qualify.main(self.files(folder, receipts) + ["--output", str(out)])
                verdict = json.loads(out.read_text())
                self.assertEqual(code, 1)
                self.assertFalse(verdict["passed"])
                self.assertFalse(verdict["checks"][check]["passed"])
                self.assertIn(f"stable-{check}: the receipt is JSON null", errors.getvalue())

    def test_duplicate_endpoint_flags_name_both_url_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, out = Path(tmp), Path(tmp) / "run"
            path = folder / "profile.json"
            path.write_text(PROFILE.read_text())
            argv = ["run", "--profile-json", str(path), "--family", "qwen3_5", "--backend", "cuda",
                    "--checkpoint", "Qwen 3.5/3.8 27B NVFP4", "--switch", "TF_QWEN_KV_PAGES=256",
                    "--stable-url", "http://127.0.0.1:8080", "--stable-fresh-url", "http://127.0.0.1:8080",
                    "--candidate-url", "http://127.0.0.1:8082", "--candidate-fresh-url", "http://127.0.0.1:8082",
                    "--out-dir", str(out)]
            with contextlib.redirect_stderr(io.StringIO()) as errors, contextlib.redirect_stdout(io.StringIO()):
                code = qualify.main(argv)
        self.assertEqual(code, 1)
        self.assertIn("--stable-fresh-url is the same endpoint as --stable-url", errors.getvalue())
        self.assertIn("--candidate-fresh-url is the same endpoint as --candidate-url", errors.getvalue())

    def test_bench_openai_serializes_the_full_digest(self):
        words = [(0, "content", word) for word in ("Fib", "onacci", " numbers", " add", " the two before")]
        with tempfile.TemporaryDirectory() as tmp, fake_served_api.serve(lambda body: fake_served_api.script(
                words, [1])) as url:
            out = Path(tmp) / "solo.json"
            saved, sys.argv = sys.argv, ["bench_openai.py", url, "fake", "--tokens", "5", "--reps", "2",
                                         "--temperatures", "0", "--output", str(out)]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    bench_openai.main()
            finally:
                sys.argv = saved
            rows = json.loads(out.read_text())
        self.assertEqual([row["evidence"][0]["token_sha256"] for row in rows], ["d" * 64, "d" * 64])
        self.assertEqual(rows[0]["evidence"][0]["token_sha"], "d" * 12)  # the legacy key stays, the digest joins it
        self.assertTrue(verify_bundle(META, {**clean_bundle(), "stable_solo": rows, "candidate_solo": rows})["passed"])


class LiveRunTests(unittest.TestCase):
    """run() over four fake servers: the receipts it writes, and the verdict they earn."""

    def profile(self, folder: Path) -> str:
        """The qwen35 profile cut to one prompt, 8 tokens and short documents, so the matrix finishes in seconds."""
        profile = json.loads(PROFILE.read_text())
        profile["prompts"] = {"poem": profile["prompts"]["poem"]}  # one prompt keeps the level matrix cheap
        profile.pop("cancel", None)
        profile.pop("evict", None)
        profile.update(tokens=8, long_items=40, conversation_context_items=40, levels=[1, 2, 4, 8],
                       skip={"cancel": "this checker runs no lifecycle gate", "evict": "this checker runs no "
                                                                                      "lifecycle gate"})
        path = folder / "profile.json"
        path.write_text(json.dumps(profile))
        return str(path)

    @contextlib.contextmanager
    def arms(self, fault=None, scales=(3.0, 0.5)):
        """Four fakes as two arms; SSE pacing is scaled per server, so speed is patched, not a sleep race.

        Every batch that must overlap is declared and read through ``GET /v1/load``, so the fake's timing windows
        (a partner window, a hold, a watched window) and the conformance producer's staggered mixed batch cost only
        wall-clock time here: the overlap these tests prove is the census's, not a race's.
        """
        original, conf, conc = fake_served_api.FakeEngine.play, conformance.together, bench_concurrent.together

        def play(engine, steps, key=None):
            scale = getattr(engine.server, "gap_scale", 1.0)
            return original(engine, [step * scale if isinstance(step, float) else step for step in steps], key)

        def declared(client, bodies, delays=None):
            with batch(client.base, len(bodies)):
                return conf(client, bodies, None)

        def declared_concurrent(base, model, specs, tokens, temperature, stagger_ms=0.0, **options):
            with self.polling(base), batch(base, len(specs)):  # the poller counts the batch open, whole
                return conc(base, model, specs, tokens, temperature, stagger_ms, **options)

        # 20 ms a token, scaled 60 ms against 10 ms: the arms' gap outlasts the CPU stalls of a loaded machine.
        with fake(True, None, pair_streams=True) as stable, fake(False) as stable_fresh, \
                fake(True, fault, pair_streams=True) as candidate, fake(False) as candidate_fresh, \
                mock.patch.object(fake_served_api.FakeEngine, "play", play), \
                mock.patch.object(fake_served_api, "TOKEN_GAP", 0.02), \
                mock.patch.object(fake_served_api, "WATCHED", 0.0), \
                mock.patch.object(fake_served_api, "PARTNER_WINDOW", 0.0), \
                mock.patch.object(fake_served_api, "HOLD", 0.0), \
                mock.patch.object(fake_served_api, "WATCHED_WINDOW", 0.0), \
                mock.patch.object(conformance, "together", declared), \
                mock.patch.object(bench_concurrent, "together", declared_concurrent):
            for url, scale in ((stable, scales[0]), (candidate, scales[1])):
                fake_served_api.SERVERS[url.rstrip("/")].gap_scale = scale
            yield {"stable-url": stable, "stable-fresh-url": stable_fresh, "candidate-url": candidate,
                   "candidate-fresh-url": candidate_fresh}

    @contextlib.contextmanager
    def polling(self, url):
        """Read GET /v1/load on one arm, so the fake counts its declared batch open instead of racing a window."""
        stop = threading.Event()

        def poll():
            while not stop.wait(0.005):
                try:
                    with urllib.request.urlopen(url + "/v1/load", timeout=2) as reply:
                        reply.read()
                except OSError:
                    pass

        thread = threading.Thread(target=poll, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=5)

    def qualify(self, fault=None, scales=(3.0, 0.5)):
        """One run(), returning its exit code, its verdict and what it printed to stderr."""
        with tempfile.TemporaryDirectory() as tmp, self.arms(fault, scales) as urls:
            folder, out = Path(tmp), Path(tmp) / "receipts"
            argv = ["run", "--profile-json", self.profile(folder), "--family", "qwen3_5", "--backend", "cuda",
                    "--checkpoint", "Qwen 3.5/3.8 27B NVFP4", "--switch", "TF_QWEN_KV_PAGES=256", "--tokens", "8",
                    "--reps", "1", "--fixture", "--out-dir", str(out)]
            for name, url in urls.items():
                argv += [f"--{name}", url]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as errors:
                code = qualify.main(argv)
            return code, json.loads((out / "qualification.json").read_text()), errors.getvalue()

    def test_a_clean_faster_candidate_passes(self):
        code, verdict, errors = self.qualify()
        self.assertEqual(code, 0, verdict["failures"] or errors)
        self.assertTrue(verdict["passed"])
        self.assertEqual((verdict["fast_exact_enabled"], verdict["device_qualified"]), (False, False))
        self.assertEqual(verdict["evidence_scope"], "fixture")
        self.assertIn("resumed timing", "\n".join(verdict["unmeasured"]))
        self.assertTrue(all(check["passed"] for check in verdict["checks"].values()), verdict["checks"])
        self.assertTrue(verdict["speed_cells"])

    def test_a_concurrent_divergence_fails(self):
        code, verdict, errors = self.qualify(fault="concurrent")
        self.assertEqual(code, 1)
        text = "\n".join(verdict["failures"])
        self.assertIn("'concurrent == solo' did not pass", text)  # the producer's own gate catches it first
        self.assertTrue(errors.startswith("FAIL:"), errors)

    def test_a_resumed_cache_miss_fails(self):
        code, verdict, errors = self.qualify(fault="resumed")
        self.assertEqual(code, 1)
        self.assertIn("reused no prompt", "\n".join(verdict["failures"]))
        self.assertTrue(errors.startswith("FAIL:"), errors)

    def test_a_slower_candidate_fails_on_the_cells_it_slows(self):
        code, verdict, errors = self.qualify(scales=(0.5, 3.0))
        self.assertEqual(code, 1)
        self.assertTrue(any("is worse than stable" in failure for failure in verdict["failures"]), verdict["failures"])
        self.assertTrue(errors.startswith("FAIL:"), errors)


if __name__ == "__main__":
    unittest.main()
