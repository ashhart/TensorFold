"""Differential checks and optional AnTT/Rattle replay for formal/rattle/speculative_accept."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC_DIR = ROOT / "formal" / "rattle" / "speculative_accept"
ANTT_LIMITS = ["--step-limit", "10000000000", "--memory-limit", "9GiB", "-j", "3"]
THEOREMS = [
    "SpecAccept.AcceptSpec.accept_len_le_k",
    "SpecAccept.AcceptSpec.committed_bounds",
    "SpecAccept.AcceptSpec.rollback_conservation",
    "SpecAccept.AcceptSpec.root_mismatch_stops_at_zero",
    "SpecAccept.AcceptSpec.accepted_tokens_match_target",
    "SpecAccept.AcceptSpec.all_match_accepts_all",
    "SpecAccept.AcceptSpec.tree_step_strict_progress",
    "SpecAccept.AcceptSpec.chain_depth_eq_row",
    "SpecAccept.TreeSanitize.scan_bound_le_budget",
    "SpecAccept.TreeSanitize.orphan_never_kept",
    "SpecAccept.TreeSanitize.forward_parent_never_kept",
    "SpecAccept.TreeSanitize.kept_child_valid",
    "SpecAccept.TreeSanitize.kept_before_mono",
    "SpecAccept.TreeSanitize.remap_preserves_topological_order",
    "SpecAccept.TreeSanitize.kept_before_le_n",
]


def _sanitize_tree(tokens, parents, budget):
    n = min(budget, len(tokens), len(parents))
    kept = [-1] * n
    out_t, out_p = [], []
    for i in range(n):
        q = parents[i]
        if q >= 0 and (q >= i or kept[q] < 0):
            continue
        kept[i] = len(out_t)
        out_t.append(tokens[i])
        out_p.append(-1 if q < 0 else kept[q])
    return out_t, out_p


def _accept_path(tokens, parents, picks):
    path = [0]
    while True:
        at = path[-1]
        want = picks[at]
        nxt = None
        for row, q in enumerate(parents):
            if q == at and tokens[row] == want:
                nxt = row
                break
        if nxt is None:
            break
        path.append(nxt)
    return path


def _antt_env():
    antt = os.environ.get("ANTT_BIN")
    core = os.environ.get("ANTT_CORE_BIN")
    std = os.environ.get("ANTT_STD")
    if not (antt and core and std):
        return None
    paths = [Path(antt), Path(core), Path(std)]
    if not all(p.exists() for p in paths):
        return None
    return paths[0], paths[1], paths[2]


class FormalSpeculativeAcceptTest(unittest.TestCase):
    def test_spec_files_exist_and_avoid_host_paths(self):
        required = [
            SPEC_DIR / "README.md",
            SPEC_DIR / "accept.rt",
            SPEC_DIR / "src" / "Lib.antt",
            SPEC_DIR / "src" / "AcceptSpec.antt",
            SPEC_DIR / "src" / "TreeSanitize.antt",
        ]
        for path in required:
            self.assertTrue(path.is_file(), f"missing {path}")
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("/" + "home/", text)
            self.assertNotIn("/" + "Users/", text)

    def test_python_reference_model_exhaustive_chains_and_trees(self):
        for k in range(1, 6):
            parents = [-1] + list(range(k))
            tokens = [10 + i for i in range(k + 1)]
            for mask in range(1 << k):
                picks = [0] * (k + 1)
                expected = 0
                matching = True
                for i in range(k):
                    if (mask >> i) & 1:
                        picks[i] = tokens[i + 1]
                        if matching:
                            expected += 1
                    else:
                        picks[i] = tokens[i + 1] + 100
                        matching = False
                path = _accept_path(tokens, parents, picks)
                self.assertEqual(path, list(range(expected + 1)))
                for row in path[1:]:
                    self.assertEqual(tokens[row], picks[parents[row]])

        out_t, out_p = _sanitize_tree([1, 2, 3, 4], [-1, 0, 5, 2], 4)
        self.assertEqual((out_t, out_p), ([1, 2], [-1, 0]))
        for idx, q in enumerate(out_p):
            if q >= 0:
                self.assertLess(q, idx)

    def test_antt_dual_kernel_and_planted_negative_controls(self):
        cfg = _antt_env()
        if cfg is None:
            self.skipTest("set ANTT_BIN, ANTT_CORE_BIN, and ANTT_STD to replay AnTT proofs")
        antt, core, std = cfg
        with tempfile.TemporaryDirectory(prefix="tf-spec-accept-antt-") as tmp:
            work = Path(tmp)
            shutil.copytree(SPEC_DIR / "src", work / "src")
            project = {
                "name": "SpecAccept",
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
            self.assertEqual([l for l in lines if l.startswith("kernel:")], ["kernel: new", "kernel: proved"])
            self.assertEqual(lines[-1], "passed")
            checked = []
            for idx, line in enumerate(lines):
                if line.startswith("-- it rests on "):
                    self.assertTrue(line.endswith("axioms: none"), line)
                    checked.append(lines[idx - 1].split('"')[1])
            self.assertEqual(checked, THEOREMS)

            # Planted negative controls: accepting on mismatch or keeping orphans must be rejected by AnTT.
            mutations = [
                (
                    "AcceptSpec.antt",
                    "cond (eqb (draft off) (pick off)) (suc (accept_from draft pick (suc off) rem)) 0",
                    "suc (accept_from draft pick (suc off) rem)",
                ),
                (
                    "TreeSanitize.antt",
                    "keep_child i q parent_kept = ltb q i && parent_kept",
                    "keep_child i q parent_kept = ltb q i",
                ),
                (
                    "TreeSanitize.antt",
                    "keep_child i q parent_kept = ltb q i && parent_kept",
                    "keep_child i q parent_kept = parent_kept",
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
                        timeout=180,
                    )
                    self.assertEqual(res.returncode, 1, f"mutation in {filename} was not rejected")
                finally:
                    target.write_text(orig, encoding="utf-8")

    def test_rattle_arm64_validate_and_run(self):
        validator = os.environ.get("RATTLE_VALIDATE")
        if not validator or not Path(validator).exists():
            self.skipTest("set RATTLE_VALIDATE to validate and execute accept.rt")
        with tempfile.TemporaryDirectory(prefix="tf-spec-accept-rt-") as tmp:
            out = Path(tmp) / "out"
            res = subprocess.run(
                [validator, str(SPEC_DIR / "accept.rt"), str(out)],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=300,
            )
            self.assertIn("PASS application words", res.stdout)
            run = subprocess.run([str(out / "app")], check=False, timeout=30)
            self.assertEqual(run.returncode, 0)


if __name__ == "__main__":
    unittest.main()
