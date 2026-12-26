"""Unit and repo-baseline tests for tools/zig/hip_xpu_safety_check.py."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import unittest

ZIG_TOOLS = Path(__file__).resolve().parents[1] / "zig"
if str(ZIG_TOOLS) not in sys.path:
    sys.path.insert(0, str(ZIG_TOOLS))

import hip_xpu_safety_check as checker


class HipXpuSafetyCheckTests(unittest.TestCase):
    def test_catches_hip_device0_hardcodes_and_allows_active_device(self):
        bad_hip = [
            "void f() { int v = 0; hipDeviceGetAttribute(&v, hipDeviceAttributeMultiprocessorCount, 0); }\n",
            "void f() { hipDeviceProp_t p; hipGetDeviceProperties(&p, 0); }\n",
            "void f() { hipSetDevice(0); }\n",
            "void f() { hipDevice_t d; hipDeviceGet(&d, 0); }\n",
        ]
        for src in bad_hip:
            hits = checker.scan_source("a.hip", src)
            self.assertEqual([(h.kind,) for h in hits], [("device0_hardcode",)], f"missed {src!r}")

        bad_zig = "pub fn f(r: anytype) void { _ = r.api.hipSetDevice(0); }\n"
        self.assertEqual([h.kind for h in checker.scan_source("zig/src/hip/a.zig", bad_zig)], ["device0_hardcode"])

        good_hip = (
            "// hipSetDevice(0);\n"
            "const char* msg = \"hipDeviceGetAttribute(&v, attr, 0)\";\n"
            "void f() {\n"
            "    int dev = 0, v = 0;\n"
            "    hipGetDevice(&dev);\n"
            "    hipDeviceGetAttribute(&v, hipDeviceAttributeMultiprocessorCount, dev);\n"
            "}\n"
        )
        self.assertEqual(checker.scan_source("ok.hip", good_hip), [])

    def test_catches_hip_static_single_device_caches_and_allows_per_device_guards(self):
        bad_bool = (
            "void launch() {\n"
            "    static bool init = false;\n"
            "    if (!init) {\n"
            "        hipFuncSetAttribute(kern, hipFuncAttributeMaxDynamicSharedMemorySize, 65536);\n"
            "        init = true;\n"
            "    }\n"
            "}\n"
        )
        self.assertEqual([(h.line, h.kind) for h in checker.scan_source("a.hip", bad_bool)],
                         [(2, "static_single_device_cache")])

        bad_scalar = (
            "int get_cus() {\n"
            "    static int cus = 0;\n"
            "    if (!cus) { int dev = 0; hipGetDevice(&dev); hipDeviceGetAttribute(&cus, attr, dev); }\n"
            "    return cus;\n"
            "}\n"
        )
        self.assertEqual([(h.line, h.kind) for h in checker.scan_source("b.hpp", bad_scalar)],
                         [(2, "static_single_device_cache")])

        good = (
            "void launch() {\n"
            "    static uint64_t done_mask = 0;\n"
            "    int dev = 0; hipGetDevice(&dev);\n"
            "    uint64_t bit = 1ULL << (dev & 63);\n"
            "    if (!(done_mask & bit)) {\n"
            "        hipFuncSetAttribute(kern, hipFuncAttributeMaxDynamicSharedMemorySize, 65536);\n"
            "        done_mask |= bit;\n"
            "    }\n"
            "}\n"
            "int get_cus() {\n"
            "    static int cus[64] = {};\n"
            "    int dev = 0; hipGetDevice(&dev);\n"
            "    if (!cus[dev]) hipDeviceGetAttribute(&cus[dev], attr, dev);\n"
            "    return cus[dev];\n"
            "}\n"
        )
        self.assertEqual(checker.scan_source("ok.hpp", good), [])

    def test_catches_hip_and_opencl_int32_overflows_and_allows_64bit_and_tiles(self):
        bad_hip = (
            "extern \"C\" __global__ void k(const float* x, float* out, int stride) {\n"
            "    const int r = blockIdx.x;\n"
            "    const int idx = r * stride;\n"
            "    out[idx + threadIdx.x] = x[r * 8192 + threadIdx.x];\n"
            "}\n"
        )
        self.assertEqual([(h.line, h.kind) for h in checker.scan_source("ov.hip", bad_hip)],
                         [(3, "int32_index_overflow"), (4, "int32_index_overflow")])

        bad_cl = (
            "KERNEL(16) void attn(global const ushort* Q, global float* PO, int NQ, int NS) {\n"
            "    const uint head = get_group_id(0), row = get_group_id(1), lane = get_sub_group_local_id();\n"
            "    const uint base = (row * NQ + head) * NS;\n"
            "    PO[(base + 0) * 256 + lane] = (float)Q[(row * NQ + head) * 256 + lane];\n"
            "}\n"
        )
        self.assertEqual([(h.line, h.kind) for h in checker.scan_source("ov.cl", bad_cl)],
                         [(3, "int32_index_overflow"), (4, "int32_index_overflow")])

        safe_cl_and_hip = (
            "KERNEL(16) void attn(global const ushort* Q, global float* PO, int NQ, int NS) {\n"
            "    const long head = get_group_id(0), row = get_group_id(1);\n"
            "    const long base = (row * NQ + head) * NS;\n"
            "    PO[(base + 0) * 256] = (float)Q[(row * NQ + head) * 256];\n"
            "}\n"
        )
        self.assertEqual(checker.scan_source("ok.cl", safe_cl_and_hip), [])

        safe_promoted = (
            "extern \"C\" __global__ void t(const float* src, float* dst, int rows, int heads, int dim) {\n"
            "    const long long head = blockIdx.x, row = blockIdx.y;\n"
            "    dst[0] = src[(head * rows + row) * dim];\n"
            "}\n"
        )
        self.assertEqual(checker.scan_source("ok.hip", safe_promoted), [])

    def test_catches_lossy_opencl_and_hip_math_and_fastmath_flags(self):
        bad_cl = (
            "__kernel void k(global float* out) {\n"
            "    float x = out[0];\n"
            "    out[0] = native_exp(x) * native_recip(1.0f + half_sqrt(x));\n"
            "}\n"
        )
        self.assertEqual([(h.line, h.kind) for h in checker.scan_source("bad.cl", bad_cl)],
                         [(3, "lossy_fast_math")])
        self.assertEqual(checker.scan_source("contract_controls.cl", bad_cl), [])

        bad_hip = (
            "__device__ float f(float x) { return __expf(x); }\n"
            "__device__ float g(float x) { return __builtin_amdgcn_rcpf(x); }\n"
        )
        self.assertEqual([(h.line, h.kind) for h in checker.scan_source("bad.hip", bad_hip)],
                         [(1, "lossy_fast_math"), (2, "lossy_fast_math")])

        bad_zig = 'const flags = "-O3 -cl-fast-relaxed-math";\nconst z = "-cl-denorms-are-zero";\n'
        self.assertEqual([(h.line, h.kind) for h in checker.scan_source("zig/build/xpu_x.zig", bad_zig)],
                         [(1, "lossy_fast_math"), (2, "lossy_fast_math")])

        good_cl = "__kernel void k(global float* out) { out[0] = exp(out[0]) / (1.0f + sqrt(out[0])); }\n"
        self.assertEqual(checker.scan_source("good.cl", good_cl), [])

    def test_allowlist_fail_closed_strict_cli_and_inkling2_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            xdir = root / "zig/kernels/xpu"
            ink = xdir / "inkling2"
            xdir.mkdir(parents=True)
            ink.mkdir(parents=True)
            cl = xdir / "k.cl"
            cl.write_text("__kernel void k(global float* o) { o[0] = native_exp(o[0]); }\n")
            (ink / "ignored.cl").write_text("__kernel void k(global float* o) { o[0] = native_exp(o[0]); }\n")
            allow = root / "allow.json"
            found = checker.scan(root)
            self.assertEqual(len(found), 1)
            self.assertEqual(checker.main([str(cl)]), 1)
            rows = [{"path": p, "kind": k, "fingerprint": fp, "count": n, "reason": "Zebin-pinned."}
                    for (p, k, fp), n in Counter(f.key() for f in found).items()]
            allow.write_text(json.dumps({"schema": 1, "entries": rows}))
            self.assertEqual(checker.check(root, allow)[1], [])

            cl.write_text("__kernel void k(global float* o) { o[0] = native_exp(o[0]); } // note\n")
            self.assertEqual(checker.check(root, allow)[1], [])

            cl.write_text(cl.read_text() + "void b() { hipSetDevice(0); }\n")
            errs = checker.check(root, allow)[1]
            self.assertTrue(any("device0_hardcode" in e for e in errs), errs)

            cl.write_text("__kernel void k(global float* o) { o[0] = exp(o[0]); }\n")
            self.assertEqual(checker.main([str(cl)]), 0)
            self.assertTrue(any("count 0, allowed 1" in e for e in checker.check(root, allow)[1]))

    def test_repo_baseline_passes_with_zero_dev0_and_zero_static_caches(self):
        found, errors = checker.check(checker.ROOT, checker.ALLOW)
        self.assertEqual(errors, [])
        self.assertFalse(any(f.kind == "device0_hardcode" for f in found))
        self.assertFalse(any(f.kind == "static_single_device_cache" for f in found))


if __name__ == "__main__":
    unittest.main()
