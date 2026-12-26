#!/usr/bin/env python3
"""Unit, security-regression, and planted-fault tests for tools/win_propagation_audit.py."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import win_propagation_audit as audit  # noqa: E402

REPO_ROOT = TOOLS_DIR.parent


def _write_files(root, files):
    for rel, content in files.items():
        path = Path(root, rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def _git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, text=True,
    ).stdout


def _make_synthetic_repo(root):
    _write_files(root, {
        "README.md": "Synthetic repository fixture.\n",
        "zig/src/families/alpha/metal/forward.zig": (
            'const mtl = @import("metal");\n'
            'const gram = lanes.grammar;\n'
            'const vis = "glv_merge_reorder_bf16";\n'
            'const arg = "gl_argmax_f32";\n'
            'pub fn step() void { _ = mtl; _ = gram; _ = vis; _ = arg; }\n'
        ),
        "zig/src/families/alpha/cuda_forward.zig": (
            'const cuda = @import("cuda");\n'
            '// TODO: add ozaki and tfsnap later\n'
            'pub const snap_fork = true;\n'
            'pub fn step() void { _ = cuda; }\n'
        ),
        "zig/src/families/alpha/front_serve.zig": (
            'const model = @import("cuda_forward.zig");\n'
            'pub fn share() []const u8 { _ = model; return "TF_KV_SHARE"; }\n'
        ),
        "zig/src/families/alpha/cuda_forward_test.zig": 'const ozaki = "ozaki";\nconst tfsnap = "tfsnap";\n',
        "zig/src/families/alpha/cuda_selftest.zig": 'const ozaki = "ozaki";\n',
        "zig/src/families/alpha/cuda_page_test_safety.zig": 'const dflash2 = true;\n',
        "zig/src/families/alpha/host_tests.zig": 'const tfsnap = true;\n',
        "zig/src/families/alpha/metal_fixture.zig": 'const ozaki = true;\n',
        "zig/src/families/alpha/hip/kv_pages.zig": (
            'const kv_pages = true;\n'
            'const exl3 = true;\n'
            'const routed = true;\n'
        ),
        "zig/src/families/alpha/config.zig": (
            'pub const Quant = enum { bf16, exl3 };\n'
            'pub const experts: u32 = 8;\n'
            'pub const snapshot_exppack = true;\n'
        ),
        "zig/kernels/metal/alpha/argmax.metal": (
            'kernel void alpha_argmax() { uint k = (u & 0x8000u) ? (0x10000u - u) : (u ^ 0x8000u); }\n'
        ),
        "zig/src/families/beta/metal_backend.zig": (
            'const mtl = @import("metal");\n'
            '/* dflash2 ozaki tfsnap */\n'
            'pub fn run() void { _ = mtl; }\n'
        ),
        "zig/src/families/beta/cuda/backend.zig": (
            'const cuda = @import("cuda");\n'
            'pub fn run() void { _ = cuda; _ = kv_pages; }\n'
        ),
        "zig/src/families/beta/vulkan/backend.zig": (
            'const vk = @import("vulkan");\n'
            'pub fn run() void { _ = vk; }\n'
        ),
        "zig/src/families/beta/xpu_backend.zig": (
            'const xpu = @import("xpu");\n'
            'pub fn run() void { _ = xpu; }\n'
        ),
        "zig/src/families/beta/rocm_runner.zig": 'const dflash2 = true;\nconst kv_pages = true;\n',
        "zig/src/families/gamma/cpu.zig": 'pub fn run() void { _ = saveSnapshot; }\n',
        "zig/src/families/qwen_shared/helper.zig": 'pub const ozaki = true;\n',
    })


class WinPropagationAuditTests(unittest.TestCase):
    """Verify real-repo accuracy, synthetic isolation, security regressions, and planted faults."""

    def test_real_repository_scan_is_factual_and_excludes_false_positives(self):
        report = audit.scan_repository(REPO_ROOT)
        self.assertEqual(report["schema_version"], audit.SCHEMA_VERSION)
        self.assertGreaterEqual(report["families_scanned"], 50)
        self.assertGreaterEqual(report["implemented_cells"], 80)
        self.assertEqual(len(report["wins"]), 7)

        matrix = report["matrix"]
        self.assertEqual(matrix["deepseek_v41"]["wins"]["ozaki2_exact_crt"]["metal"]["status"], "YES")
        self.assertEqual(matrix["lfm2"]["wins"]["int_ordered_argmax"]["metal"]["status"], "YES")
        self.assertEqual(matrix["lfm3"]["wins"]["int_ordered_argmax"]["metal"]["status"], "YES")
        self.assertEqual(matrix["qwen4"]["wins"]["int_ordered_argmax"]["cuda"]["status"], "YES")
        self.assertEqual(matrix["muse_glimmer"]["wins"]["device_spec_verify"]["cuda"]["status"], "YES")

        self.assertEqual(matrix["glm_loop"]["wins"]["int_ordered_argmax"]["metal"]["status"], "NO")
        self.assertEqual(matrix["flashnext"]["wins"]["paged_radix_cache"]["xpu"]["status"], "NO")
        self.assertEqual(matrix["deepseek_v41"]["wins"]["paged_radix_cache"]["metal"]["status"], "NO")
        self.assertEqual(matrix["ling"]["wins"]["exl3_routed_moe"]["cpu"]["status"], "NO")
        self.assertEqual(matrix["gemma4"]["wins"]["device_spec_verify"]["xpu"]["status"], "NO")
        self.assertEqual(matrix["qwen4"]["wins"]["exl3_routed_moe"]["vulkan"]["status"], "NO")
        self.assertEqual(matrix["qwen3_5"]["wins"]["paged_radix_cache"]["vulkan"]["status"], "NO")
        self.assertEqual(matrix["qwen3_5"]["wins"]["device_spec_verify"]["cpu"]["status"], "NO")
        self.assertIn("tfsnap_session", matrix["muse_glimmer"]["shared_wins"])
        self.assertEqual(matrix["muse_glimmer"]["wins"]["tfsnap_session"]["cuda"]["status"], "NO")

        for fam, entry in matrix.items():
            for wid, bmap in entry["wins"].items():
                for backend, cell in bmap.items():
                    self.assertIn(cell["status"], ("YES", "NO", "N/A"))
                    if cell["status"] == "YES":
                        self.assertTrue(cell["evidence"], f"{fam}/{backend}/{wid} missing evidence")
                        for ev in cell["evidence"]:
                            self.assertFalse(ev.startswith("/"), f"non-relative evidence path: {ev}")

    def test_synthetic_isolation_comments_hip_shared_and_word_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_synthetic_repo(tmp)
            report = audit.scan_repository(tmp)
            self.assertEqual(sorted(report["matrix"].keys()), ["alpha", "beta", "gamma"])
            self.assertEqual(report["implemented_cells"], 7)

            alpha = report["matrix"]["alpha"]
            self.assertEqual(alpha["backends"], ["metal", "cuda"])
            self.assertEqual(alpha["wins"]["int_ordered_argmax"]["metal"]["status"], "YES")
            self.assertEqual(alpha["wins"]["int_ordered_argmax"]["cuda"]["status"], "NO")
            self.assertEqual(alpha["wins"]["int_ordered_argmax"]["vulkan"]["status"], "N/A")
            self.assertEqual(alpha["wins"]["strict_tool_grammar"]["metal"]["status"], "YES")
            self.assertEqual(alpha["wins"]["paged_radix_cache"]["cuda"]["status"], "YES")
            self.assertIn("zig/src/families/alpha/front_serve.zig", alpha["wins"]["paged_radix_cache"]["cuda"]["evidence"])
            self.assertEqual(alpha["wins"]["paged_radix_cache"]["metal"]["status"], "NO")
            self.assertEqual(alpha["wins"]["tfsnap_session"]["cuda"]["status"], "NO")
            self.assertEqual(alpha["wins"]["tfsnap_session"]["metal"]["status"], "NO")
            self.assertEqual(alpha["wins"]["ozaki2_exact_crt"]["cuda"]["status"], "NO")
            self.assertEqual(alpha["wins"]["ozaki2_exact_crt"]["metal"]["status"], "NO")
            self.assertEqual(alpha["wins"]["exl3_routed_moe"]["metal"]["status"], "NO")
            self.assertEqual(alpha["wins"]["exl3_routed_moe"]["cuda"]["status"], "NO")
            self.assertEqual(alpha["wins"]["device_spec_verify"]["cuda"]["status"], "NO")
            self.assertIn("exl3_routed_moe", alpha["shared_wins"])
            self.assertIn("tfsnap_session", alpha["shared_wins"])

            beta = report["matrix"]["beta"]
            self.assertEqual(beta["backends"], ["metal", "cuda", "vulkan", "xpu"])
            self.assertEqual(beta["wins"]["paged_radix_cache"]["cuda"]["status"], "YES")
            self.assertEqual(beta["wins"]["paged_radix_cache"]["metal"]["status"], "NO")
            self.assertEqual(beta["wins"]["paged_radix_cache"]["xpu"]["status"], "NO")
            self.assertEqual(beta["wins"]["device_spec_verify"]["metal"]["status"], "NO")
            self.assertEqual(beta["wins"]["device_spec_verify"]["xpu"]["status"], "NO")

            gamma = report["matrix"]["gamma"]
            self.assertEqual(gamma["backends"], ["cpu"])
            self.assertEqual(gamma["wins"]["tfsnap_session"]["cpu"]["status"], "YES")

            self.assertFalse(
                audit.file_matches_win(
                    'const a = "gl_argmax_f32"; const b = "glv_merge_reorder_bf16";',
                    audit.WIN_BY_ID["int_ordered_argmax"],
                )
            )

    def test_json_cli_schema_determinism_and_markdown_rendering(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_synthetic_repo(tmp)
            out_j1, out_j2, out_md = io.StringIO(), io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out_j1):
                rc1 = audit.main(["--root", tmp, "--json", "--check-coverage"])
            with contextlib.redirect_stdout(out_j2):
                rc2 = audit.main(["--root", tmp, "--json", "--check-coverage"])
            self.assertEqual((rc1, rc2), (0, 0))
            self.assertEqual(out_j1.getvalue(), out_j2.getvalue())
            parsed = json.loads(out_j1.getvalue())
            for key in ("schema_version", "backends", "wins", "families_scanned", "implemented_cells", "summary", "matrix", "gaps"):
                self.assertIn(key, parsed)
            self.assertEqual(parsed["summary"]["int_ordered_argmax"]["present"], 1)
            self.assertEqual(parsed["summary"]["int_ordered_argmax"]["implemented"], 7)

            with contextlib.redirect_stdout(out_md):
                rc_m = audit.main(["--root", tmp])
            self.assertEqual(rc_m, 0)
            md = out_md.getvalue()
            self.assertIn("All-Models x All-Backends Lossless Win Propagation Matrix", md)
            self.assertIn("`alpha`", md)
            self.assertIn("`Y-...`", md)

    def test_diff_base_flags_single_scope_and_rejects_injection(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_synthetic_repo(tmp)
            _git(tmp, "init", "-q")
            _git(tmp, "config", "user.name", "test")
            _git(tmp, "config", "user.email", "test@example.com")
            _git(tmp, "add", ".")
            _git(tmp, "commit", "-q", "-m", "base")
            base_sha = _git(tmp, "rev-parse", "HEAD").strip()

            pwn = Path(tmp) / "should_not_be_created"
            for bad_base in (f"--output={pwn}", "--cached", "--staged", "-R", "README.md", "", "   ", "no-such-ref-xyz"):
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    rc_bad = audit.main(["--root", tmp, f"--diff-base={bad_base}", "--json"])
                self.assertEqual(rc_bad, 2, f"expected exit 2 for --diff-base={bad_base!r}")
                self.assertFalse(pwn.exists(), "git diff option injection created a file")

            _write_files(tmp, {
                "zig/kernels/metal/alpha/ozaki_dense_crt.metal": "kernel void ozaki_dense_crt() {}\n",
            })
            _git(tmp, "add", ".")
            _git(tmp, "commit", "-q", "-m", "add ozaki on alpha metal only")

            out_info = io.StringIO()
            with contextlib.redirect_stdout(out_info):
                rc_info = audit.main(["--root", tmp, "--diff-base", base_sha, "--json"])
            self.assertEqual(rc_info, 0)
            doc = json.loads(out_info.getvalue())
            self.assertEqual(doc["diff_report"]["resolved_base"], base_sha)
            advs = doc["diff_report"]["advisories"]
            self.assertEqual(len(advs), 1)
            adv = advs[0]
            self.assertEqual(adv["win_id"], "ozaki2_exact_crt")
            self.assertTrue(adv["single_family"])
            self.assertTrue(adv["single_backend"])
            self.assertEqual(adv["touched_families"], ["alpha"])
            self.assertEqual(adv["touched_backends"], ["metal"])
            self.assertEqual(adv["sibling_gap_count"], 6)

            out_strict = io.StringIO()
            with contextlib.redirect_stdout(out_strict):
                rc_strict = audit.main(["--root", tmp, "--diff-base", base_sha, "--fail-on-single-scope"])
            self.assertEqual(rc_strict, 1)
            self.assertIn("single-family, single-backend", out_strict.getvalue())

            _write_files(tmp, {
                "zig/kernels/cuda/beta_ozaki.cu": "__global__ void beta_ozaki() {}\n",
            })
            _git(tmp, "add", ".")
            _git(tmp, "commit", "-q", "-m", "propagate ozaki across second family and backend")

            out_multi = io.StringIO()
            with contextlib.redirect_stdout(out_multi):
                rc_multi = audit.main(["--root", tmp, "--diff-base", base_sha, "--fail-on-single-scope", "--json"])
            self.assertEqual(rc_multi, 0)
            self.assertEqual(json.loads(out_multi.getvalue())["diff_report"]["advisories"], [])

    def test_planted_fault_min_coverage_and_cli_validation_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            err_empty = io.StringIO()
            with contextlib.redirect_stderr(err_empty):
                rc_empty = audit.main(["--root", tmp, "--check-coverage"])
            self.assertEqual(rc_empty, 1)
            self.assertIn("zero model families", err_empty.getvalue())

            _make_synthetic_repo(tmp)
            err_gate = io.StringIO()
            with contextlib.redirect_stderr(err_gate):
                rc_gate = audit.main(["--root", tmp, "--check-coverage", "--min-coverage", "ozaki2_exact_crt=1"])
            self.assertEqual(rc_gate, 1)
            self.assertIn("coverage gate failed for ozaki2_exact_crt", err_gate.getvalue())

            for bad_spec in (
                "ozaki2_exact_crt=-1",
                "ozaki2_exact_crt=-999",
                "ozaki2_exact_crt=+0",
                "ozaki2_exact_crt=0_0",
                "ozaki2_exact_crt= 0 ",
                "ozaki2_exact_crt=1.5",
                "ozaki2_exact_crt=abc",
                "badformat",
                "unknown_win=0",
            ):
                err_spec = io.StringIO()
                with contextlib.redirect_stderr(err_spec):
                    rc_spec = audit.main(["--root", tmp, "--min-coverage", bad_spec])
                self.assertEqual(rc_spec, 2, f"expected exit 2 for --min-coverage {bad_spec!r}")

            for bad_flag in (["--win", "nonexistent_win"], ["--win", ""], ["--family", "nonexistent_fam"], ["--family", ""]):
                err_f = io.StringIO()
                with contextlib.redirect_stderr(err_f):
                    rc_f = audit.main(["--root", tmp, *bad_flag])
                self.assertEqual(rc_f, 2, f"expected exit 2 for {bad_flag!r}")


if __name__ == "__main__":
    unittest.main()
