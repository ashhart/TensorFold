"""Regression tests for trusted performance golden-hash verification and workflow boundaries."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import yaml
except ImportError:
    yaml = None

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import perf_receipt as pr
import test_perf_receipt as tpr
import verify_perf_golden as vpg


def _init_repo(tmp_dir):
    repo = Path(tmp_dir) / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)

    def commit(files, msg):
        for rel, text in files.items():
            target = repo / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-qm", msg], check=True)
        return subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    base_sha = commit({"README.md": "base\n"}, "base")
    subprocess.run(git + ["update-ref", "refs/remotes/origin/main", base_sha], check=True)
    return repo, git, commit, base_sha


def _make_receipt(base_sha, head_sha, token_hex_1=f"{1:064x}"):
    rec = tpr.make_valid_receipt()
    rec["git"] = {"base_sha": base_sha, "head_sha": head_sha}
    rec["prompts"]["prose_greedy"]["base"]["token_sha256"] = token_hex_1
    rec["prompts"]["prose_greedy"]["head"]["token_sha256"] = token_hex_1
    rec["draft_check"]["plain_token_sha256"] = token_hex_1
    rec["draft_check"]["draft_token_sha256"] = token_hex_1
    rec["exactness_sha256"] = pr.exactness_digest(rec["prompts"])
    rec["receipt_sha256"] = pr.receipt_digest(rec)
    return rec


GOLDEN_JSON = json.dumps({
    "Qwen/Qwen3.8-27B@rev1": {"prose_greedy": f"{1:064x}", "code_greedy": f"{2:064x}"}
})


class PerfGoldenGateTests(unittest.TestCase):
    def test_meta_only_bundle_with_no_receipts_fails(self):
        with tempfile.TemporaryDirectory() as d:
            repo, _, commit, base_sha = _init_repo(d)
            head_sha = commit({"src/code.txt": "change\n"}, "pr change without receipt")
            bundle = Path(d) / "bundle"
            bundle.mkdir()
            (bundle / "meta.json").write_text(json.dumps({"pr": 1, "base_sha": base_sha, "head_sha": head_sha}))
            action, desc = vpg.evaluate_golden_bundle(
                repo, bundle, head_sha, fetch_head=False, golden_env=GOLDEN_JSON,
            )
            self.assertEqual(action, "failure", desc)

    def test_absent_head_commit_fails(self):
        with tempfile.TemporaryDirectory() as d:
            repo, _, _, base_sha = _init_repo(d)
            bundle = Path(d) / "bundle"
            bundle.mkdir()
            (bundle / "meta.json").write_text(json.dumps({"pr": 999, "base_sha": base_sha}))
            action, desc = vpg.evaluate_golden_bundle(
                repo, bundle, "f" * 40, fetch_head=False, golden_env=GOLDEN_JSON,
            )
            self.assertEqual(action, "failure", desc)

    def test_missing_bundle_skips_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            repo, _, _, base_sha = _init_repo(d)
            empty_bundle = Path(d) / "empty"
            empty_bundle.mkdir()
            action, _ = vpg.evaluate_golden_bundle(
                repo, empty_bundle, base_sha, fetch_head=False, golden_env=GOLDEN_JSON,
            )
            self.assertEqual(action, "skip")

    def test_duplicate_basename_receipts_are_both_checked(self):
        with tempfile.TemporaryDirectory() as d:
            repo, _, commit, base_sha = _init_repo(d)
            measured_sha = commit({"src/fast.txt": "faster\n"}, "measured code")
            good = _make_receipt(base_sha, measured_sha)
            bad = _make_receipt(base_sha, measured_sha, token_hex_1="e" * 64)
            head_sha = commit(
                {
                    "docs/receipts/a/perf-receipt.json": json.dumps(bad),
                    "docs/receipts/b/perf-receipt.json": json.dumps(good),
                },
                "add two receipts with same basename",
            )
            bundle = Path(d) / "bundle"
            bundle.mkdir()
            (bundle / "meta.json").write_text(json.dumps({"pr": 1, "base_sha": "0" * 40}))
            action, desc = vpg.evaluate_golden_bundle(
                repo, bundle, head_sha, fetch_head=False, golden_env=GOLDEN_JSON,
            )
            self.assertEqual(action, "failure", desc)

            # Once both receipts match the golden map, trusted evaluation succeeds even with bogus meta.json.
            good_head = commit(
                {"docs/receipts/a/perf-receipt.json": json.dumps(good)},
                "fix first receipt",
            )
            action_ok, desc_ok = vpg.evaluate_golden_bundle(
                repo, bundle, good_head, fetch_head=False, golden_env=GOLDEN_JSON,
            )
            self.assertEqual(action_ok, "success", desc_ok)

    def test_workflow_yaml_uses_trusted_script_and_collision_free_bundle(self):
        golden_raw = (ROOT / ".github/workflows/verify-perf-golden.yml").read_text()
        self.assertIn("tools/verify_perf_golden.py", golden_raw)
        self.assertNotIn("pull/$pr_num", golden_raw)
        download = next(line for line in golden_raw.splitlines() if "gh run download" in line)
        self.assertNotIn("|| true", download)
        if yaml is not None:
            golden_wf = yaml.safe_load(golden_raw)
            golden_runs = "\n".join(str(s.get("run", "")) for s in golden_wf["jobs"]["golden-check"]["steps"])
            self.assertIn("tools/verify_perf_golden.py", golden_runs)
            self.assertNotIn("pull/$pr_num", golden_runs)

        receipt_raw = (ROOT / ".github/workflows/verify-perf-receipt.yml").read_text()
        self.assertIn("--no-renames", receipt_raw)
        self.assertIn("printf '%03d-'", receipt_raw)
        if yaml is not None:
            receipt_wf = yaml.safe_load(receipt_raw)
            receipt_runs = "\n".join(str(s.get("run", "")) for s in receipt_wf["jobs"]["verify"]["steps"])
            self.assertIn("--no-renames", receipt_runs)
            self.assertIn("printf '%03d-'", receipt_runs)


if __name__ == "__main__":
    unittest.main()
