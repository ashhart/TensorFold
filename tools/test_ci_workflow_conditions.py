"""Enforce workflow skip boundaries, cache/concurrency invariants, and PR-scoped labeled CI security."""
import re
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def zig_targets(run):
    """Name the steps one `zig build` command line asks for, without its options or the timeout's value."""
    words = run.split()
    return {word for before, word in zip(words[1:], words[2:]) if not word.startswith("-") and before != "--test-timeout"}


class WorkflowConditionTests(unittest.TestCase):
    def test_only_same_repository_landing_trains_can_skip_jobs(self):
        expected_skips = {"app.yml": 5, "no-gpu.yml": 1, "pr-fast.yml": 1, "web.yml": 4, "zig-fmt.yml": 1}
        train_condition = (
            "${{ !(startsWith(github.head_ref, 'lead/train-') && "
            "github.event.pull_request.head.repo.full_name == github.repository) }}"
        )
        for name, expected_count in expected_skips.items():
            with self.subTest(workflow=name):
                workflow = yaml.safe_load((ROOT / ".github/workflows" / name).read_text())
                jobs = workflow["jobs"]
                self.assertTrue(jobs)
                triggers = workflow.get("on", workflow.get(True))
                self.assertIn("pull_request", triggers)
                self.assertIn("workflow_dispatch", triggers)
                count = 0
                for job_name, job in jobs.items():
                    condition = str(job.get("if", ""))
                    if "github.head_ref" in condition or "github.event.pull_request.head.ref" in condition:
                        self.assertEqual(condition, train_condition, job_name)
                        count += 1
                self.assertEqual(count, expected_count)

    def test_heavy_no_gpu_jobs_run_on_main_nightly_and_dispatch_only(self):
        # These three heavy jobs stay on main, nightly, and dispatch; landing trains run them in local CI.
        workflow = yaml.safe_load((ROOT / ".github/workflows/no-gpu.yml").read_text())
        for job_name in ("zig-b", "zig-windows", "zig-macos-dev-tools"):
            with self.subTest(job=job_name):
                self.assertEqual(str(workflow["jobs"][job_name].get("if", "")), "${{ github.event_name != 'pull_request' }}")

    def test_no_gpu_pr_jobs_gate_on_base_branch_changes(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/no-gpu.yml").read_text())
        jobs = workflow["jobs"]
        self.assertIn("changes", jobs)
        for job_name in ("comfyui-moss-installer", "benchmark-clients", "pytest", "zig", "release-paths"):
            needs = jobs[job_name].get("needs", [])
            if isinstance(needs, str):
                needs = [needs]
            self.assertIn("changes", needs, job_name)

    def test_no_gpu_cache_and_concurrency_prevent_eviction_spiral(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/no-gpu.yml").read_text())
        conc = workflow["concurrency"]
        self.assertIn("refs/heads/main", str(conc["cancel-in-progress"]))
        # 2 Dec (CoS): each lead/train-* keeps its own concurrency group (github.ref) so parallel trains don't cancel each other.
        self.assertNotIn("'lead-train'", str(conc["group"]))
        for job_name in ("release-paths", "zig-macos-dev-tools"):
            for step in workflow["jobs"][job_name]["steps"]:
                if "actions/cache/save" in str(step.get("uses", "")):
                    self.assertNotIn("github.sha", str(step["with"]["key"]), job_name)
                    self.assertIn("cache-hit != 'true'", str(step.get("if", "")), job_name)

    def test_no_gpu_pr_runs_parallel_pytest_and_fast_zig_suite(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/no-gpu.yml").read_text())
        pytest_runs = "\n".join(str(s.get("run", "")) for s in workflow["jobs"]["pytest"]["steps"])
        self.assertIn("pytest-xdist", pytest_runs)
        self.assertIn("-n auto", pytest_runs)
        zig_steps = {s.get("name"): s for s in workflow["jobs"]["zig"]["steps"] if s.get("name")}
        self.assertEqual(str(zig_steps["zig build PR fast host suite"].get("if", "")), "${{ github.event_name == 'pull_request' }}")
        self.assertEqual(str(zig_steps["zig build test-host-a"].get("if", "")), "${{ github.event_name != 'pull_request' }}")

    def test_every_pr_zig_suite_is_in_the_shard_that_saves_the_cache(self):
        # Pull requests restore the cache main's `zig` job saves; a suite it never builds starts cold every time.
        steps = yaml.safe_load((ROOT / ".github/workflows/no-gpu.yml").read_text())["jobs"]["zig"]["steps"]
        runs = {s.get("name"): str(s.get("run", "")) for s in steps}
        pr, main = zig_targets(runs["zig build PR fast host suite"]), zig_targets(runs["zig build test-host-a"])
        policy = (ROOT / "zig/build/host_tests.zig").read_text()
        pinned = set(re.findall(r'"([^"]+)"', policy.split("const heavy_a = ", 1)[1].split("};", 1)[0]))
        self.assertIn("test-cuda-host", pr)
        self.assertIn("test-host-a", main)
        self.assertEqual(sorted(pr - pinned - main), [])

    def test_host_jobs_build_native_cpu_with_their_suite(self):
        # Built alone after the suite, this one large optimized executable leaves the runner's other cores idle.
        jobs = yaml.safe_load((ROOT / ".github/workflows/no-gpu.yml").read_text())["jobs"]
        for job_name, suites in (("zig", 2), ("zig-windows", 1)):
            builds = [zig_targets(s["run"]) for s in jobs[job_name]["steps"] if s.get("run", "").startswith("zig build")]
            with self.subTest(job=job_name):
                self.assertEqual(len(builds), suites)
                for targets in builds:
                    self.assertIn("native-cpu", targets)
                    self.assertIn("fuzz-cortheon", targets)

    def test_pr_fast_checks_documentation_links_on_every_pr(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/pr-fast.yml").read_text())
        triggers = workflow.get("on", workflow.get(True))
        self.assertEqual(set(triggers["pull_request"]), {"types"})
        steps = [s for s in workflow["jobs"]["fast-gate"]["steps"] if "python3 tools/doc_links.py" in str(s.get("run", ""))]
        self.assertEqual([s.get("if") for s in steps], [None])

    def test_no_issue_comment_ci_workflow_exists(self):
        self.assertFalse((ROOT / ".github/workflows/pr-ci-command.yml").exists())
        for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
            workflow = yaml.safe_load(path.read_text())
            triggers = workflow.get("on", workflow.get(True))
            self.assertNotIn("issue_comment", triggers, path.name)

    def test_pr_ci_labeled_runs_in_pr_scope_read_only_hosted_runners(self):
        raw = (ROOT / ".github/workflows/pr-ci-labeled.yml").read_text()
        self.assertNotIn("cuda-gpu", raw)
        self.assertNotIn("gpu-linux-nvidia", raw)
        workflow = yaml.safe_load(raw)
        triggers = workflow.get("on", workflow.get(True))
        self.assertEqual(triggers["pull_request"]["types"], ["labeled", "synchronize"])
        self.assertEqual(workflow.get("permissions"), {"contents": "read"})
        for job_name, job in workflow["jobs"].items():
            self.assertEqual(job.get("runs-on"), "ubuntu-24.04", job_name)
            self.assertIn("github.event.pull_request.head.repo.full_name == github.repository", str(job.get("if", "")), job_name)
            for step in job["steps"]:
                if "actions/checkout" in str(step.get("uses", "")):
                    self.assertIs(step.get("with", {}).get("persist-credentials"), False, job_name)

    def test_all_workflows_pin_external_actions_by_full_commit_sha(self):
        sha40 = re.compile(r"^[0-9a-f]{40}$")
        for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
            for line_no, line in enumerate(path.read_text().splitlines(), 1):
                match = re.search(r"\buses:\s*([^\s#]+)", line)
                if not match:
                    continue
                ref = match.group(1).strip("'\"")
                if ref.startswith(("./", "docker://")):
                    continue
                self.assertIn("@", ref, f"{path.name}:{line_no} {ref}")
                self.assertRegex(ref.rsplit("@", 1)[1], sha40, f"{path.name}:{line_no} {ref}")

    def test_dockerfile_pins_every_external_from_by_sha256_digest(self):
        digest_re = re.compile(r"@sha256:[0-9a-f]{64}$")
        stages = set()
        found = 0
        for line_no, raw in enumerate((ROOT / "Dockerfile").read_text().splitlines(), 1):
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if parts[0].upper() != "FROM":
                continue
            found += 1
            tokens = [tok for tok in parts[1:] if not tok.startswith("--")]
            image = tokens[0]
            if image not in stages and image != "scratch":  # reserved: the empty image, nothing to pull
                self.assertRegex(image, digest_re, f"Dockerfile:{line_no} unpinned FROM {image}")
            if len(tokens) >= 3 and tokens[1].upper() == "AS":
                stages.add(tokens[2])
        self.assertGreaterEqual(found, 2)


if __name__ == "__main__":
    unittest.main()
