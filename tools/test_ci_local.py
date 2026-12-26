"""Unit tests for tools/ci_local.py step planning, redaction, and Zig gating."""
import os
from pathlib import Path
import tempfile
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

    def test_redact_text_masks_an_ip_with_a_zero_padded_octet(self):
        for octets in (("192", "168", "001", "7"), ("10", "0", "0", "05")):
            with self.subTest(octets):
                redacted = ci_local.redact_text("bound to " + ".".join(octets) + " port 8080")
                self.assertEqual(redacted, "bound to <ip> port 8080")
        kept = "zig 999.1.1.1 at 127.0.0.1 with CUDA " + ".".join(("13", "3", "1", "008"))
        self.assertEqual(ci_local.redact_text(kept), kept)

    def test_fast_plan_checks_documentation_links(self):
        root = Path(__file__).resolve().parents[1]
        self.assertIn("tools/doc_links.py", [step.argv[1] for step in ci_local.fast_steps(root, None)])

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

    @unittest.skipUnless(os.name == "posix", "the stand-in zig is a shell script")
    def test_relative_zig_path_still_runs_steps_from_the_repo_root(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d, "bin", "zig")
            fake.parent.mkdir()
            fake.write_text("#!/bin/sh\necho 0.17.0\n")
            fake.chmod(0o755)
            cwd = os.getcwd()
            os.chdir(d)
            try:
                zig_bin = ci_local.find_zig("bin/zig")
                step = ci_local.Step("zig-version", (zig_bin, "version"), needs_zig=True)
                results = ci_local.run_plan(root, [step], zig_bin, "0.17.0")
            finally:
                os.chdir(cwd)
            self.assertEqual(zig_bin, str(fake.resolve()))
        self.assertEqual(results[0].status, "PASS")


if __name__ == "__main__":
    unittest.main()
