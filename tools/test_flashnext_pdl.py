#!/usr/bin/env python3
"""Guard coverage and unchanged source math, plus negative fixtures for the SASS comparison gate."""
from pathlib import Path
import hashlib
import re
import unittest
from pdl_sass_diff import compare, TOUCHED

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {'flashnext_hc.cu': 17, 'flashnext_batch.cu': 18, 'flashnext_attn.cu': 19, 'route_rows.cu': 4, 'flashnext_hc_dense.cuh': 4, 'flashnext_gdn_lanes.cuh': 4, 'flashnext_gdn_tpr.cuh': 2, 'flashnext_gdn_fused.cuh': 2, 'flashnext_qsa_tile.cuh': 1, 'flashnext_attn_lanes.cuh': 5}
MATH = {'flashnext_hc.cu': 'b674bdcf0dd1566b0e9659cc010b1457b71b9a708078ea2d01f42ea06cd72e36', 'flashnext_batch.cu': '888258abe62a3c971f45e5dc349fb6187d8c9245216e776be3f5a260d3d87ba8', 'flashnext_attn.cu': '2417f277d5d41cf3d8b5b78c6b5d24e00ab84f53feafe91a0af544b6ad6f6410', 'route_rows.cu': 'ce4f5a668a16f8831c4e4d594762320777ea21de516a04334d41da8ae9fe5a0d', 'flashnext_hc_dense.cuh': '1dccf47826d45b9dd7705692e336541823de14f2ec233f5e131793df04b4c949', 'flashnext_gdn_lanes.cuh': '65cd83cb64cf1b8455fdf6e65c0584741c99a0a647d565f8c642820f44fe46bc', 'flashnext_gdn_tpr.cuh': '9672a43214cd6c716574dc6dccc3939d4ba22760d5804fef473e1c3bece187ef', 'flashnext_gdn_fused.cuh': '49e08c303431ed440d9daa37fb2626f26bd380da4d933dc277e9dc9b3db240de', 'flashnext_qsa_tile.cuh': '021e3cb424a34bef75a756133ef3b4edfb6bbf770ff4b75842a667b763ec91ad', 'flashnext_attn_lanes.cuh': '594346762703dd665d8ec994e479ec71e8150b481c266e32a9e89f33d36b050c'}

from pdl_early_loads import PLAIN

PHASE_BRANCH = """if (__float_as_uint(inv[0]) == 0xffc0de01u) {
        const size_t at = half + (size_t)pos * (2 * half) + 2 * i; c = inv[at]; s = inv[at + 1];
    } else """

def legacy_math(text):
    return text.replace(PHASE_BRANCH, "", 1)

def entries(text):
    out = []
    for m in re.finditer(r"\b__global__\b", text):
        end = re.search(r"[;{]", text[m.end():])
        if end and end[0] == "{":
            hdr = text[m.end():m.end() + end.start()]
            clean_hdr = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", hdr)
            nm = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", clean_hdr)
            if nm and PLAIN.search(nm.group(1)):
                continue
            out.append((hdr, text[m.end() + end.end():]))
    return out

def source_problems(text, count):
    items = entries(text)
    if len(items) != count or "__ldg" in text:
        return True
    for hdr, body in items:
        if "__restrict__" in hdr or not body.lstrip().startswith("flashnext_pdl::enter();"):
            return True
    return False

class Source(unittest.TestCase):
    def test_every_entry_waits_before_any_body_statement(self):
        for name, count in COUNTS.items():
            text = (ROOT / "zig/kernels/cuda" / name).read_text()
            self.assertFalse(source_problems(text, count), name)
            self.assertTrue(source_problems(text.replace("flashnext_pdl::enter();", "", 1), count), name)

    def test_all_original_math_and_reduction_order_stays_byte_identical(self):
        for name, digest in MATH.items():
            text = (ROOT / "zig/kernels/cuda" / name).read_text()
            text = legacy_math(text)
            text = text.replace(" flashnext_pdl::enter();", "").replace(" __restrict__", "")
            text = text.replace('#include "flashnext_pdl.cuh"\n', "")
            text = text.replace("#define TF_ROUTER_PDL\n", "").replace("#undef TF_ROUTER_PDL\n", "")
            self.assertEqual(digest, hashlib.sha256(text.encode()).hexdigest(), name)

    def test_exact_phase_branch_is_the_only_permitted_math_extension(self):
        text = (ROOT / "zig/kernels/cuda/flashnext_attn.cu").read_text()
        self.assertEqual(1, text.count(PHASE_BRANCH))
        legacy = legacy_math(text)
        self.assertNotEqual(legacy, legacy_math(text.replace("(size_t)pos * (2 * half)", "(size_t)pos * half", 1)))
        self.assertNotEqual(legacy, legacy_math(text.replace("__fmul_rn(static_cast<float>(pos), inv[i])", "static_cast<float>(pos) + inv[i]", 1)))

    def test_guard_uses_existing_memory_clobber_dependency_primitives(self):
        text = (ROOT / "zig/kernels/cuda/flashnext_pdl.cuh").read_text()
        self.assertLess(text.index("qmm_frag::grid_launch();"), text.index("qmm_frag::grid_wait();"))
        text = (ROOT / "zig/kernels/cuda/common/qmm_frag.cuh").read_text()
        for instruction in ("griddepcontrol.wait;", "griddepcontrol.launch_dependents;"):
            self.assertIn('asm volatile("' + instruction + '\\n" ::: "memory")', text)

    def test_gate_has_all_modified_images_without_a_new_early_load_exception(self):
        text = (ROOT / "zig/build/cuda.zig").read_text()
        for name in TOUCHED:
            self.assertIn('std.mem.eql(u8, k.name, "' + name + '")', text)
        text = (ROOT / "tools/pdl_early_loads.py").read_text()
        self.assertNotIn("flashnext", text)

def fixture():
    good = "code for sm_121\nFunction : fn\n/*0000*/ ACQBULK;\n/*0010*/ LDG.E R0, [R2];\n"
    return {n + ".fatbin": good for n in TOUCHED} | {"qmmf.fatbin": "unchanged qmmf SASS"}

class Sass(unittest.TestCase):
    def test_unchanged_sass_passes(self):
        self.assertEqual([], compare(fixture(), fixture()))

    def test_untouched_opcode_change_is_refused(self):
        head = fixture(); head["qmmf.fatbin"] += "changed"
        self.assertTrue(compare(fixture(), head))

    def test_missing_image_is_refused(self):
        head = fixture(); del head["route_rows.fatbin"]
        self.assertTrue(compare(fixture(), head))

    def test_early_read_missing_wait_and_predicated_wait_are_refused(self):
        for bad in ("/*0000*/ LDG.E R0, [R2];\n/*0010*/ ACQBULK;", "/*0000*/ EXIT;", "/*0000*/ @P0 ACQBULK;"):
            head = fixture(); head["flashnext_attn.fatbin"] = "code for sm_121\nFunction : fn\n" + bad
            self.assertTrue(compare(fixture(), head))

if __name__ == "__main__":
    unittest.main()
