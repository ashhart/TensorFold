#!/usr/bin/env python3
"""Static unit tests for tools/zig/cuda_sm_geometry_audit.py (issue #4951)."""
import importlib.util
from pathlib import Path
import re
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
MOD_PATH = ROOT / "tools/zig/cuda_sm_geometry_audit.py"
SPEC = importlib.util.spec_from_file_location("cuda_sm_geometry_audit", MOD_PATH)
AUDIT = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = AUDIT
SPEC.loader.exec_module(AUDIT)


class CudaSmGeometryAuditTest(unittest.TestCase):
    def test_live_repo_passes_strict_check(self):
        report = AUDIT.scan_repo(ROOT)
        self.assertEqual(report["unallowlisted_gates"], [])
        self.assertEqual(report["stale_allowlist_entries"], [])
        self.assertGreaterEqual(report["dynamic_mp_file_count"], 35)
        self.assertEqual(len(AUDIT.ALLOWED_PHYSICAL_SM_GATES), 8)
        self.assertEqual(AUDIT.main(["--root", str(ROOT), "--check"]), 0)

    def test_qwen4_cuda_uses_dynamic_sm_queries(self):
        report = AUDIT.scan_repo(ROOT)
        mp_files = set(report["dynamic_mp_files"])
        for rel in (
            "zig/src/families/qwen4/cuda_fitq_weights.zig",
            "zig/src/families/qwen4/cuda_prompt.zig",
            "zig/src/families/qwen4/cuda_safetensors_experts.zig",
        ):
            self.assertIn(rel, mp_files)

    def test_wide_sm_threshold_gates_audited(self):
        report = AUDIT.scan_repo(ROOT)
        by_path = {}
        for h in report["physical_sm_gates"]:
            by_path.setdefault(h["path"], []).append(h)
        self.assertTrue(any(h["sms"] == 96 and h["allowed"] for h in by_path["zig/src/cuda/kernels.zig"]))
        qmmf_hits = [h for h in by_path["zig/src/cuda/qmmf.zig"] if h["sms"] == 96 and h["allowed"]]
        self.assertGreaterEqual(len(qmmf_hits), 2)

    def test_nvfp4_distinguishes_sm120_82_from_desktop(self):
        report = AUDIT.scan_repo(ROOT)
        nvfp4_hits = [
            h for h in report["physical_sm_gates"] if h["path"] == "zig/src/cuda/nvfp4.zig"
        ]
        self.assertGreaterEqual(len(nvfp4_hits), 2)
        self.assertTrue(all(h["sms"] in (48, 82) and h["allowed"] for h in nvfp4_hits))

    def test_registry_reports_prompt16_smallm_later_pending(self):
        report = AUDIT.scan_repo(ROOT)
        names = [item["name"] for item in report["registry_later_pending"]]
        self.assertIn("prompt16 FP8 small-row", names)

    def test_planted_unallowlisted_equality_and_threshold_sm_gates_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp)
            p = fake / "zig/src/cuda/planted_sm_bug.zig"
            p.parent.mkdir(parents=True)
            p.write_text(
                "pub fn bad(sms: usize) bool {\n"
                "    const x = .multiprocessor_count;\n"
                "    _ = x;\n"
                "    return sms == 128 or sms >= 96;\n"
                "}\n",
                encoding="utf-8",
            )
            report = AUDIT.scan_repo(fake)
            found_sms = sorted(h["sms"] for h in report["unallowlisted_gates"])
            self.assertEqual(found_sms, [96, 128])
            self.assertEqual(AUDIT.main(["--root", str(fake), "--check"]), 1)

    def test_optional_legacy_w4a8_absence_is_never_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp)
            for rel, (sms_set, _) in AUDIT.ALLOWED_PHYSICAL_SM_GATES.items():
                p = fake / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                sm_val = next(iter(sms_set))
                p.write_text(
                    f"pub fn ok(sms: usize) bool {{ _ = .multiprocessor_count; return sms == {sm_val}; }}\n",
                    encoding="utf-8",
                )
            report = AUDIT.scan_repo(fake)
            self.assertEqual(report["unallowlisted_gates"], [])
            self.assertEqual(report["stale_allowlist_entries"], [])
            self.assertEqual(AUDIT.main(["--root", str(fake), "--check"]), 0)

    def test_audit_doc_links_resolve(self):
        doc = ROOT / "docs/cuda-sm-launch-geometry-audit.md"
        text = doc.read_text(encoding="utf-8")
        self.assertIn("# CUDA SM count and launch-geometry audit", text)
        links = re.findall(r"\]\(([^)#]+)(?:#[^)]+)?\)", text)
        self.assertGreaterEqual(len(links), 10)
        for target in links:
            resolved = (doc.parent / target).resolve()
            self.assertTrue(resolved.is_file(), f"Broken doc link: {target}")


if __name__ == "__main__":
    unittest.main()
