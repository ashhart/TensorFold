"""Unit tests for tools/ci_local.py step planning, redaction, and Zig gating."""
from pathlib import Path
import unittest
from unittest.mock import patch
import ci_local


class CiLocalTests(unittest.TestCase):
    def test_redact_text_masks_home_paths_and_non_loopback_ips(self):
        sample = "err in " + "/" + "Users" + "/alice/repo at " + ".".join(("198", "51", "100", "9")) + " vs 127.0.0.1"
        redacted = ci_local.redact_text(sample)
        self.assertNotIn("alice", redacted)
        self.assertNotIn(".".join(("198", "51", "100", "9")), redacted)
        self.assertIn("<home>", redacted)
        self.assertIn("<ip>", redacted)
        self.assertIn("127.0.0.1", redacted)

    def test_os_host_plans_match_expected_platform_steps(self):
        linux_names = [s.name for s in ci_local.host_zig_steps("linux", "zig")]
        macos_names = [s.name for s in ci_local.host_zig_steps("macos", "zig")]
        win_names = [s.name for s in ci_local.host_zig_steps("windows", "zig")]
        self.assertIn("zig-test-host-a", linux_names)
        self.assertIn("zig-test-host-b", linux_names)
        self.assertIn("zig-metal-compile", macos_names)
        self.assertIn("zig-cuda-windows", win_names)

    def test_gpu_plans_cover_metal_cuda_compile_and_hip(self):
        metal = [s.name for s in ci_local.gpu_steps("metal", "macos", "zig")]
        self.assertEqual(metal, ["metal-compile", "metal-kernel-contract"])
        cc = [s.name for s in ci_local.gpu_steps("cuda-compile", "linux", "zig", nvcc="/opt/nvcc", sms="120")]
        self.assertEqual(cc, ["cuda-fatbins", "cuda-pdl-loads"])
        cuda = [s.name for s in ci_local.gpu_steps("cuda", "linux", "zig", nvcc="/opt/nvcc", sms="120")]
        self.assertIn("cuda-kernel-contract", cuda)
        self.assertIn("cuda-kernel-limits", cuda)

    def test_missing_zig_fails_when_required_and_skips_when_optional(self):
        step = ci_local.Step("zig-fmt", ("zig", "fmt", "--check"), needs_zig=True)
        root = Path(__file__).resolve().parents[1]
        failed = ci_local.run_plan(root, [step], None, "0.17.0", dry_run=False, require_zig=True)
        self.assertEqual(failed[0].status, "FAIL")
        skipped = ci_local.run_plan(root, [step], None, "0.17.0", dry_run=False, require_zig=False)
        self.assertEqual(skipped[0].status, "SKIP")

    def test_dry_run_never_executes_subprocesses(self):
        step = ci_local.Step("echo", ("echo", "hi"))
        root = Path(__file__).resolve().parents[1]
        with patch.object(ci_local.subprocess, "run") as mock_run:
            results = ci_local.run_plan(root, [step], None, "0.17.0", dry_run=True)
        mock_run.assert_not_called()
        self.assertEqual(results[0].status, "PLAN")


if __name__ == "__main__":
    unittest.main()
