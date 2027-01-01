#!/usr/bin/env python3
"""Pin Qwen4 arithmetic contract invariants and landed #6884 same-token fixes."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parent.parent


def read_text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


class Qwen4ContractPinsTest(unittest.TestCase):
    def test_contract_doc_exists_and_local_links_resolve(self):
        doc_path = ROOT / "docs/contracts/qwen4-arithmetic-contract.md"
        text = doc_path.read_text(encoding="utf-8")
        self.assertIn("# Qwen4 arithmetic and dispatch contract", text)
        links = re.findall(r"\]\(([^)#]+)(?:#[^)]+)?\)", text)
        self.assertGreaterEqual(len(links), 8)
        for target in links:
            resolved = (doc_path.parent / target).resolve()
            self.assertTrue(resolved.is_file(), f"Broken contract link: {target}")

    def test_canonical_model_type_mapping(self):
        src = read_text("zig/src/core/checkpoint_config.zig")
        for old, canonical in (
            ("qwen4_moe", "qwen4_exp"),
            ("qwen4_moe_text", "qwen4_exp_text"),
            ("qwen4_moe_vision", "qwen4_exp_vision"),
        ):
            self.assertIn(f'.{{ "{old}", "{canonical}" }}', src)

    def test_cuda_open_dispatch_boundary(self):
        src = read_text("zig/src/native/cuda_open.zig")
        self.assertIn("pub fn isFlashNextQwen4MoeOn(", src)
        self.assertIn("pub fn isQwen4On(", src)
        self.assertIn("isFlashNextRoutedExl3", src)

    def test_router_tie_and_nan_ordering(self):
        src = read_text("zig/kernels/cuda/qwen4_moe_route.cuh")
        self.assertIn("Ties retain the lower expert index", src)
        self.assertIn("isnan(v) && !isnan(values[j])", src)

    def test_swiglu_bf16_and_f32_contracts_distinct(self):
        bf16_src = read_text("zig/kernels/cuda/experts.cuh")
        self.assertIn("return bf(gv / (1.f + expf(-gv))) * uv;", bf16_src)
        fp8_src = read_text("zig/kernels/cuda/fp8_experts_parts.cuh")
        self.assertIn("constexpr int EPI_SWIGLU_F32 = 4;", fp8_src)
        self.assertIn("o[c] = g / (1.f + expf(-g)) * u;", fp8_src)

    def test_gdn_single_source_invariance(self):
        fatbin = read_text("zig/build/cuda_fatbin.zig")
        self.assertIn("flashnext_gdn.cu", fatbin)
        self.assertIn("qwen4_gdn.cu", fatbin)
        src_test = read_text("zig/src/families/qwen4/source_test.zig")
        self.assertIn("flashnext_gdn.cu", src_test)
        self.assertIn("qwen4_gdn.cu", src_test)

    def test_metal_fp8_global_scale_order(self):
        src = read_text("zig/kernels/metal/core/weight_only.h")
        self.assertIn("if (p.format == 3) return tf_wo_fp8(w[at]) * p.global_scale;", src)
        self.assertIn("return (tf_wo_fp4(code) * local_scale) * p.global_scale;", src)

    def test_fix1_metal_and_cuda_last_row_lm_head(self):
        src = read_text("zig/src/families/qwen4/lanes_adapter.zig")
        self.assertIn(
            "(E.Gpu.kind == .cuda or E.Gpu.kind == .metal) and l.e.trace == null",
            src,
        )
        self.assertIn("if (end < s.prompt_len) .none else .last", src)

    def test_fix2_cuda_build_catalog_keeps_qwen4_strict_ieee(self):
        src = read_text("zig/build/cuda_kernels.zig")
        self.assertIn("pub fn hasFastMathFlags(", src)
        # Allowlist may only shrink toward empty (or be removed entirely once zero TFQ units use fast math).
        m = re.search(
            r"pub const fast_math_allowlist\s*=\s*\[_\]\[\]const u8\{([^}]*)\};",
            src,
        )
        if m:
            self.assertIn("checkFastMathAllowlist(", src)
            entries = re.findall(r'"([^"]+)"', m.group(1))
            legacy_tfq = {"tfq3", "tfq3_moe", "tfq3_grouped", "tfq4", "tfq5", "tfq6"}
            self.assertTrue(
                set(entries).issubset(legacy_tfq),
                f"Unexpected non-TFQ unit in fast_math_allowlist: {entries}",
            )
        else:
            # Once the legacy allowlist is deleted, no kernel catalog entry may pass fast-math flags.
            catalog_body = src.split("pub fn hasFastMathFlags(", 1)[0]
            self.assertNotIn("--use_fast_math", catalog_body)
            self.assertNotIn("-use_fast_math", catalog_body)
        for unit in (
            "qwen4_projection",
            "qwen4_gdn",
            "qwen4_hc",
            "qwen4_ple",
            "fp8_experts",
            "qmmf",
            "prompt16",
            "exl3_linear",
            "exl3_experts",
        ):
            self.assertIn(f'"{unit}"', src)

    def test_fix3_flashnext_fp8_switch_parity_test_covers_qwen4_moe(self):
        src = read_text("zig/src/families/flashnext/cuda_fp8_switch_test.zig")
        self.assertIn("shape.flashnext", src)
        self.assertIn("shape.qwen4_moe", src)
        self.assertIn("host decode-vs-prompt bit equality", src)

    def test_fix4_qwen4_release_assets_sha256_pins(self):
        src = read_text("zig/src/server/qwen4_release_assets.zig")
        self.assertIn("vocab.integer == 248320", src)
        self.assertIn("hidden.integer == 2048", src)
        pins = re.findall(r'=\s*"([0-9a-f]{64})"', src)
        self.assertGreaterEqual(len(pins), 6, "Expected 6 SHA-256 asset pins")


if __name__ == "__main__":
    unittest.main()
