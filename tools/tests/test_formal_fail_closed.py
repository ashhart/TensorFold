"""Formal verification and fail-closed oracle tests for auth scopes and benchmark evidence."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tools import bench_evidence

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC_DIR = REPO_ROOT / "formal" / "rattle" / "fail_closed"
ANTT_SRC = SPEC_DIR / "src"
RATTLE_VERIFIER = SPEC_DIR / "verifier.rt"
ANTT_LIMITS = ("--step-limit", "10000000000", "--memory-limit", "9GiB")

THEOREMS = [
    "FailClosed.AuthScope.empty_scope_default_deny",
    "FailClosed.AuthScope.unscoped_full_cannot_switch",
    "FailClosed.AuthScope.unlisted_never_switches",
    "FailClosed.AuthScope.switch_only_isolated",
    "FailClosed.AuthScope.read_only_no_writes",
    "FailClosed.AuthScope.infer_only_non_escalation",
    "FailClosed.AuthScope.confidential_dominates_all_masks",
    "FailClosed.AuthScope.non_admin_requires_stateless",
    "FailClosed.BenchEvidence.incomplete_is_unverified",
    "FailClosed.BenchEvidence.missing_prompt_is_unverified",
    "FailClosed.BenchEvidence.missing_cached_is_unverified",
    "FailClosed.BenchEvidence.cached_gt_prompt_is_unverified",
    "FailClosed.BenchEvidence.cold_sound",
    "FailClosed.BenchEvidence.reused_sound",
    "FailClosed.BenchEvidence.depth_over_limit_rejected",
]


def _model_cache_state(complete: bool, prompt: int | None, cached: int | None) -> str:
    valid = complete and prompt is not None and cached is not None and cached <= prompt
    if not valid:
        return "unverified"
    return "cold" if cached == 0 else "reused"


def _antt_env() -> tuple[Path, Path, Path] | None:
    antt = os.environ.get("ANTT_BIN")
    core = os.environ.get("ANTT_CORE_BIN")
    std = os.environ.get("ANTT_STD")
    if not (antt and core and std):
        return None
    return Path(antt).resolve(), Path(core).resolve(), Path(std).resolve()


class FormalFailClosedTest(unittest.TestCase):
    def test_spec_files_exist_and_avoid_host_paths(self) -> None:
        expected = [
            SPEC_DIR / "README.md",
            RATTLE_VERIFIER,
            ANTT_SRC / "Lib.antt",
            ANTT_SRC / "AuthScope.antt",
            ANTT_SRC / "BenchEvidence.antt",
        ]
        for path in expected:
            self.assertTrue(path.is_file(), f"missing formal spec file: {path}")
            body = path.read_text(encoding="utf-8")
            self.assertNotIn("/" + "home/", body)
            self.assertNotIn("/" + "Users/", body)

    def test_bench_evidence_fail_closed_matrix(self) -> None:
        for bad in (None, True, False, -1, -99, 1.5, "10", [], {}):
            self.assertIsNone(bench_evidence.count(bad), f"count must reject {bad!r}")
        for good in (0, 1, 64, 100000):
            self.assertEqual(bench_evidence.count(good), good)

        prompts = (None, 0, 1, 5, 64)
        cacheds = (None, 0, 1, 5, 64, 65)
        for complete in (False, True):
            for prompt in prompts:
                for cached in cacheds:
                    ev = bench_evidence.Evidence()
                    ev.add({"index": 0, "delta": {"content": "ok"}})
                    usage = {}
                    if prompt is not None:
                        usage["prompt_tokens"] = prompt
                    if cached is not None:
                        usage["prompt_tokens_details"] = {"cached_tokens": cached}
                    res = ev.finish(usage, {}, complete)
                    want = _model_cache_state(complete, prompt, cached)
                    self.assertEqual(res["cache_state"], want)
                    if not complete:
                        self.assertIsNone(res["output_sha256"])
                        self.assertIsNone(res["token_sha256"])
                        self.assertIsNone(res["tool_sha256"])

        ev_empty = bench_evidence.Evidence()
        good_sha = "a" * 64
        empty_res = ev_empty.finish(
            {"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 0}},
            {"token_sha": good_sha[:12], "token_sha256": good_sha},
            True,
        )
        self.assertIsNone(empty_res["output_sha256"])
        self.assertIsNone(empty_res["token_sha256"])

        ev_mismatch = bench_evidence.Evidence()
        ev_mismatch.add({"index": 0, "delta": {"content": "hi"}})
        mismatch_res = ev_mismatch.finish(
            {"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 5}},
            {"token_sha": "b" * 12, "token_sha256": good_sha},
            True,
        )
        self.assertEqual(mismatch_res["cache_state"], "reused")
        self.assertIsNone(mismatch_res["token_sha"])
        self.assertIsNone(mismatch_res["token_sha256"])
        self.assertIsNotNone(mismatch_res["output_sha256"])

        ok_a = {"complete": True, "error": None, "token_sha256": "a" * 64}
        ok_b = {"complete": True, "error": None, "token_sha256": "b" * 64}
        self.assertIs(bench_evidence.token_equal(ok_a, dict(ok_a)), True)
        self.assertIs(bench_evidence.token_equal(ok_a, ok_b), False)
        for bad_side in (
            {"complete": False, "token_sha256": "a" * 64},
            {"complete": True, "error": "timeout", "token_sha256": "a" * 64},
            {"complete": True, "token_sha256": None},
            {"complete": True, "token_sha256": "not-hex"},
        ):
            self.assertIsNone(bench_evidence.token_equal(ok_a, bad_side))
            self.assertIsNone(bench_evidence.token_equal(bad_side, ok_a))

    def test_antt_dual_kernel_and_planted_negative_controls(self) -> None:
        cfg = _antt_env()
        if cfg is None:
            self.skipTest("set ANTT_BIN, ANTT_CORE_BIN, and ANTT_STD to replay AnTT proofs")
        antt, core, std = cfg
        with tempfile.TemporaryDirectory(prefix="tf-fail-closed-antt-") as tmp:
            work = Path(tmp)
            shutil.copytree(ANTT_SRC, work / "src")
            project = {
                "name": "FailClosed",
                "mounts": {"std": str(std), "native": str(std / "native")},
                "native-extensions": ["nat"],
            }
            (work / "antt-project.json").write_text(json.dumps(project), encoding="utf-8")
            cache = work / "cache"
            env = dict(os.environ, ANTT_CACHE_DIR=str(cache))
            subprocess.run([str(antt), "check", *ANTT_LIMITS, str(work / "src")], env=env, check=True, timeout=180)
            show = [opt for name in THEOREMS for opt in ("--show", name)]
            replay = subprocess.run(
                [str(core), "--kernel", "both", "--allow-native-ext", "nat", *ANTT_LIMITS, *show, str(cache)],
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=300,
            )
            lines = replay.stdout.splitlines()
            self.assertEqual([ln for ln in lines if ln.startswith("kernel:")], ["kernel: new", "kernel: proved"])
            self.assertEqual(lines[-1], "passed")
            checked = []
            for idx, line in enumerate(lines):
                if line.startswith("-- it rests on "):
                    self.assertTrue(line.endswith("axioms: none"), line)
                    checked.append(lines[idx - 1].split('"')[1])
            self.assertEqual(checked, THEOREMS)

            # Planted negative controls: unscoped switch, admin bypassing confidential, or cached > prompt accepted.
            mutations = [
                (
                    "AuthScope.antt",
                    "may_switch m = has_listed m && (has_admin m || has_switch m)",
                    "may_switch m = has_admin m || has_switch m",
                ),
                (
                    "AuthScope.antt",
                    "cond ((has_admin m && not confidential) || not is_object) false (",
                    "cond (has_admin m || not is_object) false (",
                ),
                (
                    "BenchEvidence.antt",
                    "let valid = complete && has_prompt && has_cached && leb cached prompt in",
                    "let valid = complete && has_prompt && has_cached in",
                ),
            ]
            for filename, old, new in mutations:
                target = work / "src" / filename
                orig = target.read_text(encoding="utf-8")
                self.assertEqual(orig.count(old), 1)
                try:
                    target.write_text(orig.replace(old, new, 1), encoding="utf-8")
                    res = subprocess.run(
                        [str(antt), "check", *ANTT_LIMITS, str(work / "src")],
                        env=env,
                        text=True,
                        capture_output=True,
                        check=False,
                        timeout=180,
                    )
                    self.assertNotEqual(res.returncode, 0, f"planted mutation unexpectedly passed: {new}")
                finally:
                    target.write_text(orig, encoding="utf-8")

    def test_rattle_arm64_validate_and_run(self) -> None:
        validate = os.environ.get("RATTLE_VALIDATE")
        if not validate:
            self.skipTest("set RATTLE_VALIDATE to validate and execute verifier.rt")
        with tempfile.TemporaryDirectory(prefix="tf-fail-closed-rt-") as tmp:
            out_dir = Path(tmp) / "run"
            res = subprocess.run(
                [validate, str(RATTLE_VERIFIER), str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("PASS application words", res.stdout + res.stderr)
            elf = out_dir / "app"
            self.assertTrue(elf.is_file())
            run = subprocess.run([str(elf)], capture_output=True, check=False)
            self.assertEqual(run.returncode, 0)


if __name__ == "__main__":
    unittest.main()
