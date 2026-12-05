"""Unit tests for tools/ci_scope.py path classification and fail-open behavior."""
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
            "tools/receipt_prompts.json",
            "tools/test_ci_local.py",
            "tools/test_ci_scope.py",
            "tools/test_ci_workflow_conditions.py",
            "tools/test_perf_receipt.py",
            "tools/test_pr_check.py",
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

if __name__ == "__main__":
    unittest.main()
