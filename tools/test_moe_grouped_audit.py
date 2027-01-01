#!/usr/bin/env python3
"""Static unit tests for tools/zig/moe_grouped_audit.py (issue #3622)."""
import importlib.util
from pathlib import Path
import re
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
MOD_PATH = ROOT / "tools/zig/moe_grouped_audit.py"
SPEC = importlib.util.spec_from_file_location("moe_grouped_audit", MOD_PATH)
AUDIT = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = AUDIT
SPEC.loader.exec_module(AUDIT)


class MoeGroupedAuditTest(unittest.TestCase):
    def test_live_repo_passes_strict_check(self):
        report = AUDIT.scan_repo(ROOT)
        self.assertEqual(report["gpu_ungrouped_families"], [])
        self.assertEqual(report["unlisted_host_families"], [])
        self.assertEqual(report["stale_host_catalog"], [])
        self.assertEqual(report["gpu_grouped_count"], 24)
        self.assertEqual(report["host_or_helper_count"], 6)
        self.assertEqual(report["moe_family_count"], 30)
        self.assertEqual(AUDIT.main(["--root", str(ROOT), "--check"]), 0)

    def test_expected_core_families_have_direct_backend_markers(self):
        report = AUDIT.scan_repo(ROOT)
        by_name = {f["family"]: f for f in report["families"]}
        for fam in (
            "deepseek_v41",
            "drama3",
            "ernie5_5",
            "flashnext",
            "gemma4",
            "glm",
            "hy4_flash",
            "inkling2",
            "nemochonk",
            "nemotron",
            "qwen3_5",
            "qwen4",
        ):
            self.assertEqual(by_name[fam]["status"], "gpu_grouped_markers", fam)
            self.assertTrue(by_name[fam]["grouped_markers"], fam)
            self.assertTrue(by_name[fam]["backend_markers"].get("cuda"), fam)

    def test_uocr_opt_in_grouped_prompt_note_and_partial_backends_reported(self):
        report = AUDIT.scan_repo(ROOT)
        by_name = {f["family"]: f for f in report["families"]}
        self.assertIn("TF_UOCR_GROUPED_PROMPT", by_name["uocr"]["note"])
        self.assertIn("cuda", by_name["uocr"]["backends_without_direct_markers"])
        self.assertTrue(report["partial_backend_families"])

    def test_planted_ungrouped_gpu_moe_with_router_and_ungrouped_comment_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp)
            fam = fake / "zig/src/families/planted_moe"
            fam.mkdir(parents=True)
            (fam / "config.zig").write_text(
                "pub const Config = struct { num_experts: u32 = 64 };\n",
                encoding="utf-8",
            )
            # Deliberately includes generic Router/offsets tokens, a string "grouped",
            # and a comment mentioning "ungrouped!" to ensure zero false greens.
            (fam / "cuda_forward.zig").write_text(
                'const cuda = @import("cuda");\n'
                'pub const Router = struct { offsets: usize = 0, tag: []const u8 = "grouped" };\n'
                "// Launches 1 kernel per token (ungrouped!)\n"
                "pub fn step(n: usize) void {\n"
                "    var i: usize = 0;\n"
                "    while (i < n) : (i += 1) {}\n"
                "    _ = cuda;\n"
                "}\n",
                encoding="utf-8",
            )
            report = AUDIT.scan_repo(fake)
            self.assertEqual(len(report["gpu_ungrouped_families"]), 1)
            self.assertEqual(report["gpu_ungrouped_families"][0]["family"], "planted_moe")
            self.assertEqual(report["gpu_ungrouped_families"][0]["grouped_markers"], [])
            self.assertEqual(AUDIT.main(["--root", str(fake), "--check"]), 1)

    def test_audit_doc_links_resolve(self):
        doc = ROOT / "docs/moe-grouped-launch-audit.md"
        text = doc.read_text(encoding="utf-8")
        self.assertIn("# MoE grouped expert launch audit", text)
        links = re.findall(r"\]\(([^)#]+)(?:#[^)]+)?\)", text)
        self.assertGreaterEqual(len(links), 8)
        for target in links:
            resolved = (doc.parent / target).resolve()
            self.assertTrue(resolved.is_file(), f"Broken doc link: {target}")


if __name__ == "__main__":
    unittest.main()
