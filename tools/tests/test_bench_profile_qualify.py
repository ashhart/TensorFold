"""The qualification checker's fail-closed rules: the producers' own receipts, and a live run over fake servers."""
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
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

PROFILE = TOOLS / "conformance_profiles" / "qwen35-cuda.json"
REAL_CONFORMANCE = TOOLS.parent / "docs" / "receipts" / "glm53-cuda-f3bed06e" / "records" / "conformance.json"
OLD_CONCURRENT = Path(__file__).resolve().parent / "fixtures" / "receipt-concurrent-857b11bb8.json"
META = {"family": "qwen3_5", "backend": "cuda", "checkpoint": "Org/Model@rev",
        "switch": "TF_QWEN_KV_PAGES=256"}
GATES = ("drafted == plain", "repeat == first", "concurrent == solo", "resumed == fresh")


def sha(key) -> str:
    """A stable full digest for one request key, so both arms of a receipt can agree."""
    return hashlib.sha256(repr(key).encode()).hexdigest()


def conformance_receipt(family="qwen3_5 on CUDA", checkpoint="a public checkpoint Org/Model@rev", levels=(1, 2, 4, 8),
                        prompts=("poem", "copy"), modes=("greedy", "sampled"), turns=3, plant=None,
                        gates=GATES):
    """A conformance.py receipt: one row per prompt, mode, draft setting and level, with overlap and cached turns."""
    rows = []
    for name in prompts:
        for mode in modes:
            for draft in (True, False):
                key = [name, mode, draft]
                rows.append({"kind": "solo", "key": key, "status": 200, "sha": sha(key), "prompt": 9, "cached": 0,
                             "tokens": 8, "accepted": 2 if draft else 0, "drafted": 3 if draft else 0})
    for level in levels:
        for mode in modes:
            for draft in (True, False):
                for i in range(level):
                    key = [prompts[i % len(prompts)], mode, draft]
                    rows.append({"kind": f"concurrent{level}", "key": key, "status": 200, "sha": sha(key),
                                 "prompt": 9, "cached": 0, "tokens": 8, "accepted": 2, "drafted": 3})
    for mode in modes:
        for draft in (True, False):
            for name in (*prompts, "long"):
                key = [name, mode, draft]
                rows.append({"kind": "mixed", "key": key, "status": 200, "sha": sha(key), "tokens": 8})
    rows.append({"kind": "overlap", "peaks": [2, 2, 4, 8]})
    for mode in modes:
        for turn in range(turns):
            key = [mode, turn]
            rows.append({"kind": "fresh", "key": key, "status": 200, "sha": sha(key), "cached": 0, "tokens": 8})
            rows.append({"kind": "resumed", "key": key, "status": 200, "sha": sha(key), "tokens": 8,
                         "cached": 0 if turn == 0 else 4096})
    profile = {"name": "qwen35-cuda", "family": family, "checkpoint": checkpoint, "tokens": 8, "seed": 7,
               "levels": list(levels), "ignore_eos": True, "prompts": dict.fromkeys(prompts, "p"),
               "conversation": ["a", "b", "c"], "sampled": {"temperature": 0.8}}
    return {"profile": profile, "plant": plant, "stream": False, "servers": [], "rows": rows,
            "gates": [{"gate": name, "passed": name in gates, "counts": {}, "line": "ok"} for name in GATES]}


def concurrent_receipt(prompts=("code", "chat"), levels=(1, 2, 4, 8), tokens=8, tps=100.0):
    """A bench_concurrent.py receipt: cells, repetitions, per-stream evidence and the alone/serial comparisons."""
    cells = []
    for prompt in prompts:
        for streams in levels:
            digest = sha([prompt, streams])
            reference = {"token_sha256": digest, "complete": True, "tokens": tokens}
            pair = {"concurrent": dict(reference), "alone": dict(reference), "serial": dict(reference)}
            rep = {"evidence": [dict(reference) for _ in range(streams)], "failed": 0, "unmeasured": 0,
                   "timing_valid": True, "overlapped": True if streams >= 2 else None,
                   "comparisons": [pair]}
            cells.append({"prompt": prompt, "temperature": 0.0, "streams": streams, "thinking": "not applicable",
                          "failed": 0, "unmeasured": 0, "timing_valid": True, "reps": [rep],
                          "aggregate_tps": tps * streams, "per_stream_tps": tps, "request": {"decode_tps": tps},
                          "alone": {"equal": streams, "unequal": 0, "failed": 0},
                          "serial": {"equal": streams, "unequal": 0, "failed": 0, "accepted": 2, "plain_drafted": 0}})
    return {"label": "", "tokens": tokens, "mixed": False, "cells": cells}


def solo_receipt(tps=100.0, prompts=("fibonacci-raw", "gpu-chat-no-think")):
    """A bench_openai.py receipt: rows keyed by prompt and temperature, each with its own evidence."""
    return [{"prompt": name, "temperature": 0.0, "tokens": 8, "thinking": "not applicable",
             "decode_tps_median": tps,
             "evidence": [{"complete": True, "tokens": 8, "token_sha256": sha(name)}]} for name in prompts]


def resumed_receipt(seconds=1.0, phase="ready", qualified=True):
    """A bench_warm_turns.py receipt: a qualified warm pass with a cold first turn and a resumed continuation."""
    return {"schema_version": 1, "phase": phase, "case_id": "4k", "model": "fake", "temperature": 0,
            "seed": 1234, "prompt_fixture_sha256": "f" * 64, "qualified": qualified,
            "assertions": {"first_turn_starts_cold": True, "continuation_cache_requirement": True},
            "first_turn": {"complete": True, "completion_tokens": 8, "cached_tokens": 0,
                           "token_sha256": sha("first"), "client_end_to_end_seconds": seconds},
            "continuation": {"complete": True, "completion_tokens": 8, "cached_tokens": 4096,
                             "token_sha256": sha("continuation"), "client_end_to_end_seconds": seconds,
                             "client_ttft_seconds": seconds / 2}}


def clean_bundle() -> dict:
    """The receipts of a run that must pass: the same workload twice, with a faster candidate."""
    return {"stable_conformance": conformance_receipt(), "candidate_conformance": conformance_receipt(),
            "stable_concurrent": concurrent_receipt(), "candidate_concurrent": concurrent_receipt(tps=130.0)}


class BundleTests(unittest.TestCase):
    """Every rule, and the control that must turn it red."""

    @staticmethod
    def rows(receipts, name, kind):
        return [row for row in receipts[name]["rows"] if row["kind"] == kind]

    @staticmethod
    def cell(receipts, name, prompt, streams):
        return next(cell for cell in receipts[name]["cells"]
                    if cell["prompt"] == prompt and cell["streams"] == streams)

    def bundle(self, change=None, meta=None):
        receipts = clean_bundle()
        if change is not None:
            change(receipts)
        return verify_bundle({**META, **(meta or {})}, receipts)

    def fails(self, change, *needles, meta=None) -> dict:
        """The verdict a mutated bundle earns: refused, and naming each expected reason."""
        verdict = self.bundle(change, meta)
        self.assertFalse(verdict["passed"], verdict["failures"])
        text = "\n".join(verdict["failures"])
        for needle in needles:
            self.assertIn(needle, text)
        return verdict

    def test_a_clean_bundle_passes_and_claims_no_qualification(self):
        verdict = self.bundle()
        self.assertTrue(verdict["passed"], verdict["failures"])
        self.assertEqual((verdict["schema"], verdict["scope"], verdict["evidence_scope"]),
                         ("tf-profile-qualify-v1", "receipt_verification_only", "supplied_receipts"))
        self.assertEqual((verdict["fast_exact_enabled"], verdict["device_qualified"]), (False, False))
        self.assertTrue(all(check["passed"] for check in verdict["checks"].values()), verdict["checks"])
        self.assertEqual(verdict["metadata"]["matched_in_receipts"]["family_on_backend"], "qwen3_5 on CUDA")
        self.assertIn("resumed timing", "\n".join(verdict["unmeasured"]))
        self.assertEqual((verdict["checks"]["solo"]["measured"], verdict["checks"]["concurrent"]["measured"]),
                         (False, True))  # a check that measured nothing says so
        self.assertTrue(verdict["speed_cells"])

    def test_fixture_evidence_is_named_as_a_fixture(self):
        verdict = verify_bundle({**META, "fixture": True}, clean_bundle())
        self.assertEqual((verdict["evidence_scope"], verdict["device_qualified"]), ("fixture", False))

    def test_metadata_must_be_present_publishable_and_about_a_switch(self):
        home = "/" + "Users/example/model"
        address = "10.0." + "0.5"
        cases = {"family empty": ({"family": ""}, "--family is empty"),
                 "checkpoint empty": ({"checkpoint": " "}, "--checkpoint is empty"),
                 "switch empty": ({"switch": ""}, "--switch is empty"),
                 "backend unknown": ({"backend": "rocm"}, "--backend 'rocm' is not one of"),
                 "home path": ({"checkpoint": home}, "home-directory path"),
                 "remote address": ({"switch": address}, "non-loopback IPv4 address"),
                 "profile named": ({"switch": "--profile fast-exact"}, "--switch names a profile")}
        for why, (meta, needle) in cases.items():
            with self.subTest(why=why):
                self.fails(None, needle, meta=meta)

    def test_the_arms_must_measure_the_same_workload(self):
        cases = {"profile prompts": lambda r: r["candidate_conformance"]["profile"].update(prompts={"poem": "p"}),
                 "profile seed": lambda r: r["candidate_conformance"]["profile"].update(seed=8),
                 "profile tokens": lambda r: r["candidate_conformance"]["profile"].update(tokens=9),
                 "receipt tokens": lambda r: r["candidate_concurrent"].update(tokens=9),
                 "receipt mixed": lambda r: r["candidate_concurrent"].update(mixed=True)}
        for why, change in cases.items():
            with self.subTest(why=why):
                verdict = self.fails(change, "differs between the arms")
                self.assertTrue(any("workload" in failure or "tokens" in failure or "mixed" in failure
                                    for failure in verdict["failures"]), verdict["failures"])

    def test_arm_identity_must_match_the_supplied_family_backend_and_checkpoint(self):
        cases = {"another family": (lambda r: r["candidate_conformance"]["profile"].update(
            family="gemma4 on CUDA"), META, "names gemma4 on CUDA, not qwen3_5 on cuda"),
                 "another backend": (lambda r: r["stable_conformance"]["profile"].update(family="qwen3_5 on Metal"),
                                     META, "names qwen3_5 on Metal, not qwen3_5 on cuda"),
                 "unreadable family": (lambda r: r["stable_conformance"]["profile"].update(family="qwen3_5"),
                                       META, "does not read"),
                 "another checkpoint": (lambda r: r["candidate_conformance"]["profile"].update(
                     checkpoint="some other checkpoint"), META, "does not name --checkpoint"),
                 "another level set": (lambda r: r["candidate_conformance"]["profile"].update(levels=[1, 2]),
                                        META, "miss [4, 8]")}
        for why, (change, meta, needle) in cases.items():
            with self.subTest(why=why):
                self.fails(change, needle, meta=meta)

    def test_malformed_reply_evidence_fails(self):
        cases = {"sha null": ({"sha": None}, "64-hex"),
                 "12-character prefix": ({"sha": "a" * 12}, "64-hex"),
                 "uppercase digest": ({"sha": "A" * 64}, "64-hex"),
                 "no tokens": ({"tokens": 0}, "positive integer"),
                 "status 500": ({"status": 500}, "status 500"),
                 "error body": ({"error": "boom"}, "error 'boom'")}
        for why, (changes, needle) in cases.items():
            with self.subTest(why=why):
                def change(receipts, changes=changes):
                    self.rows(receipts, "candidate_conformance", "solo")[0].update(changes)
                self.fails(change, needle)

    def test_missing_requests_and_kinds_fail(self):
        cases = {
            "no solo rows": lambda r: r["candidate_conformance"].update(
                rows=[row for row in r["candidate_conformance"]["rows"] if row["kind"] != "solo"]),
            "no resumed rows": lambda r: r["candidate_conformance"].update(
                rows=[row for row in r["candidate_conformance"]["rows"] if row["kind"] != "resumed"]),
            "no fresh rows": lambda r: r["stable_conformance"].update(
                rows=[row for row in r["stable_conformance"]["rows"] if row["kind"] != "fresh"]),
            "no level eight": lambda r: r["candidate_conformance"].update(
                rows=[row for row in r["candidate_conformance"]["rows"] if row["kind"] != "concurrent8"]),
            "one request fewer": lambda r: r["candidate_conformance"]["rows"].pop(0),
            "no reply rows": lambda r: r["stable_conformance"].update(rows=[]),
            "no overlap peaks": lambda r: r["candidate_conformance"].update(
                rows=[row for row in r["candidate_conformance"]["rows"] if row["kind"] != "overlap"]),
            "no concurrent cell": lambda r: r["candidate_concurrent"].update(
                cells=[cell for cell in r["candidate_concurrent"]["cells"] if cell["streams"] != 8]),
        }
        cases.update({"no conformance receipt": lambda r: r.update(stable_conformance=None),
                      "no concurrent receipt": lambda r: r.update(candidate_concurrent=None)})
        for why, change in cases.items():
            with self.subTest(why=why):
                self.fails(change, "stable" if "conformance receipt" in why else "")

    def test_one_short_overlap_peak_fails(self):
        def change(receipts):
            next(row for row in receipts["candidate_conformance"]["rows"] if row["kind"] == "overlap")["peaks"] = [1, 2]
        self.fails(change, "never show two requests open at once")

    def test_token_drift_in_any_kind_fails(self):
        cases = {"solo": "solo", "level 1": "concurrent1", "level 2": "concurrent2", "level 4": "concurrent4",
                 "level 8": "concurrent8", "mixed": "mixed", "resumed": "resumed", "fresh": "fresh"}
        for why, kind in cases.items():
            with self.subTest(why=why):
                def change(receipts, kind=kind):
                    self.rows(receipts, "candidate_conformance", kind)[0]["sha"] = sha("drift")
                self.fails(change, f"{kind} [", "token_sha256")

    def test_cache_counts_must_prove_cold_and_reuse(self):
        def resumed_zero(receipts):
            next(row for row in self.rows(receipts, "candidate_conformance", "resumed") if row["key"][1] == 1)[
                "cached"] = 0
        def fresh_warm(receipts):
            self.rows(receipts, "stable_conformance", "fresh")[0]["cached"] = 5
        for why, change, needle in (("resumed turn reused nothing", resumed_zero, "reused no prompt"),
                                    ("fresh turn was warm", fresh_warm, "did not run cold")):
            with self.subTest(why=why):
                self.fails(change, needle)

    def test_planted_skipped_or_failed_gates_fail(self):
        cases = {"planted": lambda r: r["candidate_conformance"].update(plant="concurrent"),
                 "skipped": lambda r: r["candidate_conformance"]["gates"][0].update(skipped=True),
                 "failed": lambda r: r["stable_conformance"]["gates"][2].update(passed=False, line="1 unequal"),
                 "missing": lambda r: r["stable_conformance"]["gates"].pop()}
        for why, change in cases.items():
            with self.subTest(why=why):
                self.fails(change, "conformance:")

    def test_concurrent_cell_health_and_overlap(self):
        cases = {"timing invalid": lambda c: c.update(timing_valid=False),
                 "failed run": lambda c: c.update(failed=1),
                 "unmeasured run": lambda c: c.update(unmeasured=1),
                 "no alone check": lambda c: c.pop("alone"),
                 "alone vacuous": lambda c: c["alone"].update(vacuous="no two streams decoding at once"),
                 "serial vacuous": lambda c: c["serial"].update(vacuous="the drafted runs accepted no draft"),
                 "no overlap": lambda c: c["reps"][0].update(overlapped=False),
                 "short evidence": lambda c: c["reps"][0]["evidence"].pop(),
                 "incomplete reply": lambda c: c["reps"][0]["evidence"][0].update(complete=False),
                 "no digest": lambda c: c["reps"][0]["evidence"][0].update(token_sha256=None)}
        for why, change in cases.items():
            with self.subTest(why=why):
                def mutate(receipts, change=change):
                    change(self.cell(receipts, "candidate_concurrent", "chat", 2))
                self.fails(mutate, "concurrent:")

    def test_a_single_regressed_cell_fails_among_improved_ones(self):
        def change(receipts):
            for cell in receipts["candidate_concurrent"]["cells"]:
                for metric in ("aggregate_tps", "per_stream_tps"):
                    cell[metric] *= 1.3
                cell["request"]["decode_tps"] *= 1.3
            slow = self.cell(receipts, "candidate_concurrent", "chat", 4)
            slow["aggregate_tps"] = 399.0  # 1% under stable's 400.0, while every other cell improves by 30%
        verdict = self.fails(change, "cell ['chat', 0.0, 4, 'not applicable']: aggregate_tps")
        self.assertEqual([failure for failure in verdict["failures"] if "is worse than stable" in failure],
                         ["concurrent: cell ['chat', 0.0, 4, 'not applicable']: aggregate_tps 399 is worse than "
                          "stable 400 (+-0.25%)".replace("+-", "-")])
        self.assertGreater(len(verdict["speed_cells"]), 20)

    def test_non_finite_and_boolean_rates_fail(self):
        cases = {"NaN": float("nan"), "inf": float("inf"), "true": True, "zero": 0, "negative": -1.0}
        for why, value in cases.items():
            for metric in ("aggregate_tps", "per_stream_tps", "request.decode_tps"):
                with self.subTest(why=why, metric=metric):
                    def change(receipts, metric=metric, value=value):
                        slow = self.cell(receipts, "candidate_concurrent", "code", 1)
                        if metric.startswith("request."):
                            slow["request"]["decode_tps"] = value
                        else:
                            slow[metric] = value
                    self.fails(change, "not both finite positive numbers")

    def test_optional_solo_receipts_pass_and_fail(self):
        clean = {**clean_bundle(), "stable_solo": solo_receipt(), "candidate_solo": solo_receipt(tps=120.0)}
        self.assertTrue(verify_bundle(META, clean)["passed"])
        self.assertNotIn("solo speed", "\n".join(verify_bundle(META, clean)["unmeasured"]))
        cases = {"slower row": (lambda r: r["candidate_solo"][0].update(decode_tps_median=90.0), "decode_tps_median"),
                 "drifted digest": (lambda r: r["candidate_solo"][0]["evidence"][0].update(token_sha256=sha("x")),
                                    "token_sha256"),
                 "no evidence": (lambda r: r["candidate_solo"][0].update(evidence=[]), "no evidence rows"),
                 "another row set": (lambda r: r["candidate_solo"].pop(), "only stable has"),
                 "not a list": (lambda r: r.update(candidate_solo={}), "non-empty JSON list")}
        for why, (change, needle) in cases.items():
            with self.subTest(why=why):
                receipts = {**clean_bundle(), "stable_solo": solo_receipt(), "candidate_solo": solo_receipt()}
                change(receipts)
                self.assertFalse(verify_bundle(META, receipts)["passed"])
                self.assertIn(needle, "\n".join(verify_bundle(META, receipts)["failures"]))

    def test_optional_resumed_receipts_pass_and_fail(self):
        clean = {**clean_bundle(), "stable_resumed": resumed_receipt(), "candidate_resumed": resumed_receipt(0.8)}
        verdict = verify_bundle(META, clean)
        self.assertTrue(verdict["passed"], verdict["failures"])
        self.assertNotIn("resumed timing", "\n".join(verdict["unmeasured"]))
        cases = {"slower continuation": (lambda r: r["candidate_resumed"]["continuation"].update(
            client_end_to_end_seconds=1.5), "is worse than stable"),
                 "cold phase": (lambda r: r.update(candidate_resumed=resumed_receipt(phase="cold")),
                                "--phase cold runs no warm pass"),
                 "not qualified": (lambda r: r.update(candidate_resumed=resumed_receipt(qualified=False)),
                                   "is not qualified"),
                 "cache miss": (lambda r: r["candidate_resumed"]["continuation"].update(cached_tokens=0),
                                "reused no prompt"),
                 "drifted digest": (lambda r: r["candidate_resumed"]["first_turn"].update(token_sha256=sha("y")),
                                    "token_sha256"),
                 "another case": (lambda r: r["candidate_resumed"].update(case_id="8k"), "differs between the arms")}
        for why, (change, needle) in cases.items():
            with self.subTest(why=why):
                receipts = {**clean_bundle(), "stable_resumed": resumed_receipt(),
                            "candidate_resumed": resumed_receipt()}
                change(receipts)
                self.assertFalse(verify_bundle(META, receipts)["passed"])
                self.assertIn(needle, "\n".join(verify_bundle(META, receipts)["failures"]))

    def test_a_real_conformance_receipt_is_read_and_refused_for_what_it_lacks(self):
        doc, old = json.loads(REAL_CONFORMANCE.read_text()), json.loads(OLD_CONCURRENT.read_text())
        verdict = verify_bundle({"family": "glm", "backend": "cuda", "checkpoint": "GLM-5.3", "switch": "TF_X=1"},
                                {"stable_conformance": doc, "candidate_conformance": copy.deepcopy(doc),
                                 "stable_concurrent": old, "candidate_concurrent": copy.deepcopy(old)})
        self.assertFalse(verdict["passed"])
        text = "\n".join(verdict["failures"])
        self.assertIn("miss [4, 8]", text)  # the glm53 profile ran levels 1 and 2 only
        self.assertIn("no alone check", text)  # origin/main 857b11bb8 wrote no --alone comparisons
        self.assertEqual(verdict["metadata"]["matched_in_receipts"]["profile"], "glm53-cuda")
        self.assertNotIn("did not run cold", text)  # its resumed cache counts are read, not guessed


class CommandLineTests(unittest.TestCase):
    """The CLI's file handling, its exit codes and the receipt bench_openai writes."""

    def write(self, folder: Path, name: str, payload) -> str:
        path = folder / f"{name}.json"
        path.write_text(json.dumps(payload))
        return str(path)

    def argv(self, folder: Path, **overrides):
        """A verify command over the clean bundle, with one receipt optionally replaced."""
        receipts = clean_bundle()
        for name in ("stable_conformance", "candidate_conformance", "stable_concurrent", "candidate_concurrent"):
            key = name.replace("_", "-")
            if key not in overrides:
                overrides[key] = self.write(folder, key, receipts[name])
        argv = ["verify", "--family", "qwen3_5", "--backend", "cuda", "--checkpoint", "Org/Model@rev",
                "--switch", "TF_QWEN_KV_PAGES=256"]
        for name, path in overrides.items():
            if path:
                argv += [f"--{name}", path]
        return argv

    def test_missing_unreadable_and_half_pairs_are_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            broken = folder / "broken.json"
            broken.write_text("{")
            absent = folder / "absent.json"
            out = folder / "verdict.json"
            with contextlib.redirect_stderr(io.StringIO()) as errors, contextlib.redirect_stdout(io.StringIO()):
                code = qualify.main(self.argv(folder) + ["--output", str(out)])
            self.assertEqual(code, 0, errors.getvalue())
            verdict = json.loads(out.read_text())
            self.assertTrue(verdict["passed"])
            self.assertEqual((verdict["fast_exact_enabled"], verdict["device_qualified"]), (False, False))
            self.assertEqual(sorted(verdict["receipts"]), ["candidate_concurrent", "candidate_conformance",
                                                           "stable_concurrent", "stable_conformance"])
            self.assertNotIn("Users", json.dumps(verdict))  # a verdict names bytes, not local paths
            with contextlib.redirect_stderr(io.StringIO()) as errors, contextlib.redirect_stdout(io.StringIO()):
                code = qualify.main(self.argv(folder, **{"stable-conformance": str(absent),
                                                        "candidate-conformance": str(absent),
                                                        "stable-concurrent": str(absent),
                                                        "candidate-concurrent": str(broken),
                                                        "stable-solo": str(broken)}))
            self.assertEqual(code, 1)
            text = errors.getvalue()
            self.assertIn("stable-conformance: cannot read the receipt", text)
            self.assertIn("candidate-conformance: cannot read the receipt", text)
            self.assertIn("candidate-concurrent: the receipt is not valid JSON", text)
            self.assertIn("pass both --stable-solo and --candidate-solo", text)
            self.assertTrue(text.startswith("FAIL:"), text)

    def test_a_tampered_receipt_is_refused_by_the_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            slow = concurrent_receipt(tps=99.0)
            argv = self.argv(folder, **{"candidate-concurrent": self.write(folder, "candidate-concurrent", slow)})
            with contextlib.redirect_stderr(io.StringIO()) as errors, contextlib.redirect_stdout(io.StringIO()):
                code = qualify.main(argv)
        self.assertEqual(code, 1)
        self.assertIn("is worse than stable", errors.getvalue())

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
        """Four fakes as two arms; SSE pacing is scaled per server, so speed is patched, not a sleep race."""
        original, conf, conc = fake_served_api.FakeEngine.play, conformance.together, bench_concurrent.together

        def play(engine, steps, key=None):
            scale = getattr(engine.server, "gap_scale", 1.0)
            return original(engine, [step * scale if isinstance(step, float) else step for step in steps], key)

        def declared(client, bodies, delays=None):
            with batch(client.base, len(bodies)):
                return conf(client, bodies, delays)

        def declared_concurrent(base, model, specs, tokens, temperature, stagger_ms=0.0, **options):
            with self.polling(base), batch(base, len(specs)):  # the poller counts the batch open, whole
                return conc(base, model, specs, tokens, temperature, stagger_ms, **options)

        with fake(True, None, pair_streams=True) as stable, fake(False) as stable_fresh, \
                fake(True, fault, pair_streams=True) as candidate, fake(False) as candidate_fresh, \
                mock.patch.object(fake_served_api.FakeEngine, "play", play), \
                mock.patch.object(fake_served_api, "TOKEN_GAP", 0.0005), \
                mock.patch.object(fake_served_api, "WATCHED", 0.0), \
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
                    "--checkpoint", "Qwen 3.5/3.8 27B NVFP4", "--switch", "TF_QWEN_KV_PAGES=256", "--tokens", "24",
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
        self.assertIn("concurrent", text)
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
