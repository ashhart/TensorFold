"""Validate pull_request vs push-to-main CI parity across GitHub workflows."""
import ast
from pathlib import Path
import sys
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ci_scope

HEAVY_MAIN_ONLY_JOBS = {"zig-b", "zig-windows", "zig-macos-dev-tools"}
BENCH_TEST_PATTERNS = (
    "test_bench*.py",
    "test_evidence*.py",
    "test_leaderboard_verify.py",
    "test_quality_receipt*.py",
)


def _load_workflow(name):
    return yaml.safe_load((ROOT / ".github/workflows" / name).read_text(encoding="utf-8"))


def _needs_list(job):
    needs = job.get("needs", [])
    return [needs] if isinstance(needs, str) else list(needs)


class WorkflowPrParityTests(unittest.TestCase):
    def test_benchmark_clients_runs_ubuntu_and_windows_on_scoped_prs(self):
        workflow = _load_workflow("no-gpu.yml")
        job = workflow["jobs"]["benchmark-clients"]
        self.assertIn("changes", _needs_list(job))
        self.assertEqual(str(job.get("if", "")), "${{ needs.changes.outputs.bench == 'true' }}")
        matrix_os = job["strategy"]["matrix"]["os"]
        self.assertIsInstance(matrix_os, list, "benchmark-clients matrix.os must not exclude PRs")
        self.assertEqual(set(matrix_os), {"ubuntu-latest", "windows-latest"})
        self.assertTrue(ci_scope.classify(["tools/bench_agent_traces.py"])["bench"])
        self.assertTrue(ci_scope.classify(["tools/tests/test_bench_agent_traces.py"])["bench"])
        self.assertFalse(ci_scope.classify(["docs/ci.md"])["bench"])

    def test_release_paths_runs_macos_metal_compile_and_release_checks_on_matching_prs(self):
        workflow = _load_workflow("no-gpu.yml")
        changes = workflow["jobs"]["changes"]
        self.assertIn("metal", changes["outputs"])
        self.assertIn("release_paths", changes["outputs"])
        scope_runs = "\n".join(str(s.get("run", "")) for s in changes["steps"])
        self.assertIn("metal=true", scope_runs)
        self.assertIn("release_paths=true", scope_runs)

        job = workflow["jobs"]["release-paths"]
        self.assertIn("changes", _needs_list(job))
        cond = str(job.get("if", ""))
        self.assertIn("github.event_name != 'pull_request'", cond)
        self.assertIn("needs.changes.outputs.metal == 'true'", cond)
        self.assertIn("needs.changes.outputs.release_paths == 'true'", cond)
        self.assertNotIn("always()", cond)

        matrix_os = str(job["strategy"]["matrix"]["os"])
        self.assertIn("macos-26", matrix_os)
        self.assertIn("ubuntu-24.04", matrix_os)
        self.assertIn("ubuntu-24.04-arm", matrix_os)
        self.assertIn("needs.changes.outputs.release_paths == 'true'", matrix_os)

        step_runs = "\n".join(str(s.get("run", "")) for s in job["steps"])
        self.assertIn("zig build test-metal-compile", step_runs)
        self.assertIn("zig build -Dfixed-cpu check-release-paths", step_runs)
        for step in job["steps"]:
            if "actions/cache/save" in str(step.get("uses", "")):
                self.assertIn("github.event_name != 'pull_request'", str(step.get("if", "")))

        self.assertTrue(ci_scope.classify(["zig/kernels/metal/core/exl3_ozaki_moe.metal"])["metal"])
        self.assertFalse(ci_scope.classify(["docs/ci.md"])["metal"])
        self.assertFalse(ci_scope.classify(["zig/src/core/root.zig"])["metal"])
        self.assertTrue(ci_scope.classify(["zig/build/check_release_paths.zig"])["release_paths"])
        self.assertFalse(ci_scope.classify(["docs/ci.md"])["release_paths"])

    def test_benchmark_clients_direct_tool_imports_trigger_bench_scope(self):
        tools_py = {p.stem: p.relative_to(ROOT).as_posix() for p in TOOLS_DIR.glob("*.py")}
        imported = set()
        for pattern in BENCH_TEST_PATTERNS:
            for test_file in sorted((TOOLS_DIR / "tests").glob(pattern)):
                tree = ast.parse(test_file.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        names = [alias.name.split(".")[0] for alias in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        names = [node.module.split(".")[0]]
                    else:
                        continue
                    for name in names:
                        if name in tools_py:
                            imported.add(tools_py[name])
        self.assertTrue(imported)
        missing = sorted(path for path in imported if not ci_scope.classify([path])["bench"])
        self.assertEqual(missing, [], f"benchmark-clients test imports missing from bench scope: {missing}")

    def test_path_filtered_workflows_match_push_and_pull_request_paths(self):
        checked = []
        for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
            workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
            triggers = workflow.get("on", workflow.get(True)) or {}
            push_cfg = triggers.get("push")
            pr_cfg = triggers.get("pull_request")
            if isinstance(push_cfg, dict) and isinstance(pr_cfg, dict):
                push_paths = push_cfg.get("paths")
                pr_paths = pr_cfg.get("paths")
                if push_paths is not None and pr_paths is not None:
                    checked.append(path.name)
                    self.assertEqual(push_paths, pr_paths, path.name)
        self.assertGreaterEqual(len(checked), 5)

    def test_only_documented_heavy_jobs_skip_all_pull_requests(self):
        skipped = {}
        for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
            workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
            triggers = workflow.get("on", workflow.get(True)) or {}
            if "push" not in triggers or "pull_request" not in triggers:
                continue
            for job_name, job in workflow.get("jobs", {}).items():
                cond = str(job.get("if", "")).strip()
                if cond == "${{ github.event_name != 'pull_request' }}":
                    skipped.setdefault(path.name, set()).add(job_name)
                matrix = (job.get("strategy") or {}).get("matrix") or {}
                for axis, spec in matrix.items():
                    if isinstance(spec, str) and "pull_request" in spec and job_name != "release-paths":
                        self.fail(f"{path.name}:{job_name} matrix.{axis} gates on pull_request: {spec}")
        self.assertEqual(skipped, {"no-gpu.yml": HEAVY_MAIN_ONLY_JOBS})


if __name__ == "__main__":
    unittest.main()
