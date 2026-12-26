"""Unit tests for tools/ci_scope.py path classification and fail-open behavior."""
import os
import subprocess
import tempfile
import unittest
import ci_scope


class CiScopeTests(unittest.TestCase):
    def test_docs_only_skips_heavy_zig_and_pytest(self):
        scopes = ci_scope.classify(["docs/ci.md", "CONTRIBUTING.md"])
        self.assertFalse(scopes["zig"])
        self.assertFalse(scopes["pytest"])
        self.assertFalse(scopes["bench"])
        self.assertFalse(scopes["app"])

    def test_environment_docs_still_trigger_zig_and_pytest(self):
        for doc in ("docs/environment.md", "docs/environment-names.md"):
            with self.subTest(doc=doc):
                scopes = ci_scope.classify([doc])
                self.assertTrue(scopes["zig"])
                self.assertTrue(scopes["pytest"])

    def test_receipt_docs_trigger_bench_and_pytest_not_zig(self):
        scopes = ci_scope.classify(["docs/receipts/example/README.md"])
        self.assertFalse(scopes["zig"])
        self.assertTrue(scopes["pytest"])
        self.assertTrue(scopes["bench"])

    def test_app_and_web_only_changes_stay_scoped(self):
        app = ci_scope.classify(["app/src/index.ts"])
        self.assertTrue(app["app"])
        self.assertFalse(app["zig"])
        self.assertFalse(app["pytest"])
        web = ci_scope.classify(["web/tensorfold_web/server.py"])
        self.assertTrue(web["web"])
        self.assertFalse(web["zig"])
        self.assertFalse(web["pytest"])

    def test_zig_and_unknown_files_fail_open(self):
        for path in ("zig/src/core/root.zig", "build.zig", "mystery_new_file.txt"):
            with self.subTest(path=path):
                scopes = ci_scope.classify([path])
                self.assertTrue(scopes["zig"])
                self.assertTrue(scopes["pytest"])

    def test_empty_or_scope_tool_edits_enable_all_scopes(self):
        self.assertTrue(all(ci_scope.classify([]).values()))
        self.assertTrue(all(ci_scope.classify(["tools/ci_scope.py"]).values()))
        self.assertTrue(all(ci_scope.classify([".github/workflows/no-gpu.yml"]).values()))


    def test_non_zig_workflows_and_standalone_tools_skip_zig_not_pytest(self):
        paths = (
            ".github/workflows/pr-fast.yml",
            ".github/workflows/verify-perf-golden.yml",
            ".github/workflows/verify-perf-receipt.yml",
            "tools/ci_local.py",
            "tools/perf_receipt.py",
            "tools/pr_check.py",
            "tools/pr_check_exact.py",
            "tools/pr_check_lexer.py",
            "tools/pr_check_pins.py",
            "tools/receipt_prompts.json",
            "tools/test_ci_local.py",
            "tools/test_ci_scope.py",
            "tools/test_ci_workflow_conditions.py",
            "tools/test_perf_receipt.py",
            "tools/test_pr_check.py",
            "tools/test_zero_lossy_bypasses.py",
            "tools/test_zero_lossy_gate.py",
        )
        for path in paths:
            with self.subTest(path=path):
                scopes = ci_scope.classify([path])
                self.assertFalse(scopes["zig"])
                self.assertTrue(scopes["pytest"])

    def test_zig_helper_and_unknown_tools_still_fail_open(self):
        for path in ("tools/zig/env_names.py", "tools/unlisted_helper.py"):
            with self.subTest(path=path):
                scopes = ci_scope.classify([path])
                self.assertTrue(scopes["zig"])
                self.assertTrue(scopes["pytest"])

    def test_pure_python_bench_evidence_and_tests_skip_zig_not_bench_or_pytest(self):
        paths = (
            "tools/bench_suite.py",
            "tools/bench/prompts_v1.json",
            "tools/bench/mtp2485/test_receipts.py",
            "tools/evidence_index.py",
            "tools/evidence_capabilities.py",
            "tools/quality_receipt/qr_math.py",
            "tools/tests/test_bench_suite.py",
            "tools/tests/test_evidence_index.py",
            "tools/tests/test_leaderboard_verify.py",
            "tools/tests/fake_served_api.py",
        )
        for path in paths:
            with self.subTest(path=path):
                scopes = ci_scope.classify([path])
                self.assertFalse(scopes["zig"])
                self.assertTrue(scopes["pytest"])
                self.assertTrue(scopes["bench"])

    def test_zig_wired_tools_tests_and_fixtures_still_trigger_zig(self):
        paths = (
            "tools/tests/test_draft_parity.py",
            "tools/tests/test_cuda_prefill_drafter.py",
            "tools/tests/test_cuda_prefill_ledger.py",
            "tools/tests/fixtures/proposal-vocab-manifest.json",
            "tools/tests/fixtures/proposal-vocab-receipts.jsonl",
        )
        for path in paths:
            with self.subTest(path=path):
                scopes = ci_scope.classify([path])
                self.assertTrue(scopes["zig"])
                self.assertTrue(scopes["pytest"])
                self.assertTrue(scopes["bench"])

    def test_changed_paths_keeps_the_old_path_of_a_moved_file(self):
        with tempfile.TemporaryDirectory() as d:
            g = ["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
            subprocess.run(["git", "init", "-q", "-b", "main", d], check=True)
            os.makedirs(os.path.join(d, "zig"))
            with open(os.path.join(d, "zig", "helper.zig"), "w") as f:
                f.write("pub fn helper() u32 {\n    return 7;\n}\n")
            subprocess.run(g + ["add", "-A"], check=True)
            subprocess.run(g + ["commit", "-qm", "base"], check=True)
            subprocess.run(g + ["checkout", "-qb", "topic"], check=True)
            os.makedirs(os.path.join(d, "docs"))
            subprocess.run(g + ["mv", "zig/helper.zig", "docs/helper.zig"], check=True)
            subprocess.run(g + ["commit", "-qm", "move"], check=True)
            paths = ci_scope.changed_paths(d, "main")
            self.assertEqual(paths, ["docs/helper.zig", "zig/helper.zig"])
            self.assertTrue(ci_scope.classify(paths)["zig"])

    def test_metal_and_release_paths_scopes_trigger_strictly_on_matching_paths(self):
        for path in (
            "zig/kernels/metal/core/exl3_ozaki_moe.metal",
            "zig/runtime_sources/completion.zig",
            "zig/build/metal_prompt_sources.zig",
            "zig/metal_runtime_inventory.zig",
        ):
            with self.subTest(metal=path):
                scopes = ci_scope.classify([path])
                self.assertTrue(scopes["metal"])
                self.assertFalse(scopes["release_paths"])
        for path in ("zig/build/check_release_paths.zig", "zig/build/release_paths_step.zig"):
            with self.subTest(release_paths=path):
                scopes = ci_scope.classify([path])
                self.assertTrue(scopes["release_paths"])
                self.assertFalse(scopes["metal"])
        for path in ("docs/ci.md", "zig/src/core/root.zig", "tools/bench_suite.py"):
            with self.subTest(unrelated=path):
                scopes = ci_scope.classify([path])
                self.assertFalse(scopes["metal"])
                self.assertFalse(scopes["release_paths"])

    def test_benchmark_support_tools_trigger_bench_scope(self):
        for path in (
            "tools/adaptive_protocol.py",
            "tools/bulk_http.py",
            "tools/bulk_json.py",
            "tools/cache_pool.py",
            "tools/conformance_lifecycle.py",
            "tools/leaderboard_verify.py",
            "tools/quality_suite.py",
            "tools/conformance_profiles/example.json",
        ):
            with self.subTest(path=path):
                self.assertTrue(ci_scope.classify([path])["bench"])


if __name__ == "__main__":
    unittest.main()
