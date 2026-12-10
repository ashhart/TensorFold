#!/usr/bin/env python3
"""Guard coverage and unchanged source math, plus negative fixtures for the SASS comparison gate."""
from pathlib import Path
import hashlib
import re
import unittest
from pdl_sass_diff import compare, TOUCHED

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {'flashnext_hc.cu': 17, 'flashnext_ple_lanes.cuh': 1, 'flashnext_batch.cu': 17, 'flashnext_attn.cu': 19, 'route_rows.cu': 4, 'flashnext_hc_dense.cuh': 4, 'flashnext_head_screen.cuh': 8, 'flashnext_gdn_lanes.cuh': 6, 'flashnext_gdn_replay.cuh': 2, 'flashnext_gdn_tpr.cuh': 2, 'flashnext_gdn_fused.cuh': 2, 'flashnext_qsa_tile.cuh': 1, 'flashnext_attn_lanes.cuh': 5, 'flashnext_qsa_fp8.cuh': 13, 'flashnext_qsa_cast.cuh': 1}
MATH = {'flashnext_hc.cu': '6691bccea8a8ec79fff110bdb20f0e510f4380a3704f0ae517fdcfa81ce31220', 'flashnext_ple_lanes.cuh': 'ebf903a658365b156cd0bfe74a828f8c4ddd260afc9fe238db027d6b22fe1965', 'flashnext_batch.cu': '79a9db2d06a95a7e1dd20f8f14c0aa95758c73b9ab6823919c70d5f809373cb0', 'flashnext_attn.cu': '5567f87c1bf2c711e09f98bcdfc44acff5fe3428db660a0a668b390df6bf05b4', 'route_rows.cu': '4920100c1999fd5f4f2ad04066cb97ec311f19971ac588adfd4eb1e4e89212c1', 'flashnext_hc_dense.cuh': '1dccf47826d45b9dd7705692e336541823de14f2ec233f5e131793df04b4c949', 'flashnext_head_screen.cuh': '31da990be2c74fc7d44a9550556cea3f76a2e3aba6edf4ec6eff65cdfe689e07', 'flashnext_gdn_lanes.cuh': '82aa9fd272d12d9993ffb3e2b765382dcddb6bce7b6b170c7e36a5ca236d5f69', 'flashnext_gdn_replay.cuh': '77e741553f02a0946f919eb9dab8efe9915fee7a01c37ac39338843ce01bcaab', 'flashnext_gdn_tpr.cuh': '9596ef5d26e314c176607a08feec7714b66090b698afe12426466fe7eeeb03dc', 'flashnext_gdn_fused.cuh': '49e08c303431ed440d9daa37fb2626f26bd380da4d933dc277e9dc9b3db240de', 'flashnext_qsa_tile.cuh': '021e3cb424a34bef75a756133ef3b4edfb6bbf770ff4b75842a667b763ec91ad', 'flashnext_attn_lanes.cuh': '240b611c168341c1045a2376b840865966f394087f483d01961d5106a9676f1f'}
MATH = {'flashnext_hc.cu': '6691bccea8a8ec79fff110bdb20f0e510f4380a3704f0ae517fdcfa81ce31220', 'flashnext_ple_lanes.cuh': 'ebf903a658365b156cd0bfe74a828f8c4ddd260afc9fe238db027d6b22fe1965', 'flashnext_batch.cu': '249b1ecd262f9ca928f71246d5249f9bcb2d0bd3fa02a95d763ca818484b8052', 'flashnext_attn.cu': '5567f87c1bf2c711e09f98bcdfc44acff5fe3428db660a0a668b390df6bf05b4', 'route_rows.cu': '4920100c1999fd5f4f2ad04066cb97ec311f19971ac588adfd4eb1e4e89212c1', 'flashnext_hc_dense.cuh': '1dccf47826d45b9dd7705692e336541823de14f2ec233f5e131793df04b4c949', 'flashnext_head_screen.cuh': '31da990be2c74fc7d44a9550556cea3f76a2e3aba6edf4ec6eff65cdfe689e07', 'flashnext_gdn_lanes.cuh': '626c32f87291f7bdf66b7a8bc31dfdb23834a21b3bd8dfeef6ba8ffff1912b68', 'flashnext_gdn_replay.cuh': '77e741553f02a0946f919eb9dab8efe9915fee7a01c37ac39338843ce01bcaab', 'flashnext_gdn_tpr.cuh': '9596ef5d26e314c176607a08feec7714b66090b698afe12426466fe7eeeb03dc', 'flashnext_gdn_fused.cuh': '49e08c303431ed440d9daa37fb2626f26bd380da4d933dc277e9dc9b3db240de', 'flashnext_qsa_tile.cuh': '021e3cb424a34bef75a756133ef3b4edfb6bbf770ff4b75842a667b763ec91ad', 'flashnext_attn_lanes.cuh': '3d8e8f89294cbe624c9322159edf5fc13325f57a8715118a19244e3c3ebcb647'}
FP8_MATH = {'flashnext_qsa_fp8.cuh': '2675b69653a68e9a4448c037b197b8be23ad1d425fa916446cefff607b74ed1f', 'flashnext_qsa_cast.cuh': 'e48355b64ebf983b233433ec79baccf9d0d5b395a5970b585499b858846c042c'}

from pdl_early_loads import PLAIN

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
            text = (ROOT / "zig/kernels/cuda" / name).read_text(encoding="utf-8")
            self.assertFalse(source_problems(text, count), name)
            self.assertTrue(source_problems(text.replace("flashnext_pdl::enter();", "", 1), count), name)

    def test_all_original_math_and_reduction_order_stays_byte_identical(self):
        for name, digest in MATH.items():
            text = (ROOT / "zig/kernels/cuda" / name).read_text(encoding="utf-8")
            text = text.replace(" flashnext_pdl::enter();", "").replace(" __restrict__", "")
            text = text.replace('#include "flashnext_pdl.cuh"\n', "")
            text = text.replace("#define TF_ROUTER_PDL\n", "").replace("#undef TF_ROUTER_PDL\n", "")
            self.assertEqual(digest, hashlib.sha256(text.encode()).hexdigest(), name)


    def test_fp8_source_math_is_pinned(self):
        for name, digest in FP8_MATH.items():
            text = (ROOT / "zig/kernels/cuda" / name).read_text(encoding="utf-8")
            text = text.replace(" flashnext_pdl::enter();", "").replace(" __restrict__", "")
            self.assertEqual(digest, hashlib.sha256(text.encode()).hexdigest(), name)

    def test_guard_uses_existing_memory_clobber_dependency_primitives(self):
        text = (ROOT / "zig/kernels/cuda/flashnext_pdl.cuh").read_text(encoding="utf-8")
        self.assertLess(text.index("qmm_frag::grid_launch();"), text.index("qmm_frag::grid_wait();"))
        text = (ROOT / "zig/kernels/cuda/common/qmm_frag.cuh").read_text(encoding="utf-8")
        for instruction in ("griddepcontrol.wait;", "griddepcontrol.launch_dependents;"):
            self.assertIn('asm volatile("' + instruction + '\\n" ::: "memory")', text)

    def test_gate_has_all_modified_images_without_a_new_early_load_exception(self):
        text = (ROOT / "zig/build/cuda.zig").read_text(encoding="utf-8")
        for name in TOUCHED:
            self.assertIn('std.mem.eql(u8, k.name, "' + name + '")', text)
        text = (ROOT / "tools/pdl_early_loads.py").read_text(encoding="utf-8")
        self.assertNotIn("flashnext", text)

    def test_min_sm_80_len_checks_carry_capability_guard(self):
        min80 = set()
        for line in (ROOT / "zig/build/cuda_kernels.zig").read_text(encoding="utf-8").splitlines():
            nm = re.search(r'\.name\s*=\s*"([^"]+)"', line)
            ms = re.search(r"\.min_sm\s*=\s*(\d+)", line)
            if nm and ms and int(ms.group(1)) >= 80:
                min80.add(nm.group(1))

        def unguarded(text):
            bad = []
            for i, line in enumerate(text.splitlines(), 1):
                if line.lstrip().startswith("//"):
                    continue
                for m in re.finditer(r"\bcuda\.kernels\.([A-Za-z0-9_]+)\.len\b", line):
                    if m.group(1) in min80 and not re.search(r"(?:cap|currentCapability\(\)\)?)\s*>=\s*(?:80|90)", line):
                        bad.append((i, m.group(1)))
            return bad

        checked = 0
        for p in sorted((ROOT / "zig/src").rglob("*.zig")):
            if p.name.endswith("_test.zig"):
                continue
            text = p.read_text(encoding="utf-8")
            if "cuda.kernels." not in text:
                continue
            checked += sum(1 for m in re.finditer(r"\bcuda\.kernels\.([A-Za-z0-9_]+)\.len\b", text) if m.group(1) in min80)
            self.assertEqual([], unguarded(text), p.relative_to(ROOT).as_posix())
        self.assertGreaterEqual(checked, 10)
        sample = (ROOT / "zig/src/families/flashnext/cuda_batch_kernels.zig").read_text(encoding="utf-8")
        self.assertTrue(unguarded(sample.replace("cap >= 80 and ", "", 1)))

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
