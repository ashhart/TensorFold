"""Unit and repo-baseline tests for tools/zig/cuda_safety_check.py."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import unittest

ZIG_TOOLS = Path(__file__).resolve().parents[1] / "zig"
if str(ZIG_TOOLS) not in sys.path:
    sys.path.insert(0, str(ZIG_TOOLS))

import cuda_safety_check as checker


class CudaSafetyCheckTests(unittest.TestCase):
    def test_catches_hardcoded_device0_in_cuda_and_zig(self):
        cu_cases = [
            "void f() { int sms = 0; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0); }\n",
            "void f() { cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); }\n",
            "void f() { cudaSetDevice(0); }\n",
            "void f() { CUdevice d; cuDeviceGet(&d, 0); }\n",
            "void f() { int v = 0; cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0); }\n",
        ]
        for src in cu_cases:
            hits = checker.scan_source("test.cu", src, is_zig=False)
            self.assertEqual(len(hits), 1, f"expected 1 dev0 hit for {src!r}, got {hits}")
            self.assertEqual(hits[0].kind, "device0_hardcode")

        zig_cases = [
            "pub fn f(d: anytype) void { var dev: c_int = 0; _ = d.api.cuDeviceGet(&dev, 0); }\n",
            "pub fn f(d: anytype) void { var sms: c_int = 0; _ = d.api.cuDeviceGetAttribute(&sms, .mp, 0); }\n",
        ]
        for src in zig_cases:
            hits = checker.scan_source("zig/src/cuda/foo.zig", src, is_zig=True)
            self.assertEqual(len(hits), 1, f"expected 1 zig dev0 hit for {src!r}, got {hits}")
            self.assertEqual(hits[0].kind, "device0_hardcode")

    def test_allows_active_device_queries_and_comments(self):
        cu_ok = (
            "// cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);\n"
            "const char* msg = \"cudaSetDevice(0)\";\n"
            "void f() {\n"
            "    int dev = 0, sms = 0;\n"
            "    cudaGetDevice(&dev);\n"
            "    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);\n"
            "    cudaDeviceProp p;\n"
            "    cudaGetDeviceProperties(&p, dev);\n"
            "}\n"
        )
        self.assertEqual(checker.scan_source("ok.cu", cu_ok, is_zig=False), [])

        zig_ok = (
            "// cuDeviceGet(&dev, 0)\n"
            "pub fn f(d: anytype, ordinal: c_int) void {\n"
            "    var dev: c_int = 0;\n"
            "    _ = d.api.cuCtxGetDevice(&dev);\n"
            "    _ = d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev);\n"
            "    _ = d.api.cuDeviceGet(&dev, ordinal);\n"
            "}\n"
        )
        self.assertEqual(checker.scan_source("zig/src/cuda/ok.zig", zig_ok, is_zig=True), [])

    def test_catches_static_single_device_caches_and_allows_per_device_guards(self):
        bad_bool = (
            "void launch() {\n"
            "    static bool init = false;\n"
            "    if (!init) {\n"
            "        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);\n"
            "        init = true;\n"
            "    }\n"
            "}\n"
        )
        hits = checker.scan_source("a.cu", bad_bool)
        self.assertEqual([(h.line, h.kind) for h in hits], [(2, "static_single_device_cache")])

        bad_lambda = (
            "void launch() {\n"
            "    static const bool carved = [] {\n"
            "        cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100);\n"
            "        return true;\n"
            "    }();\n"
            "}\n"
        )
        hits = checker.scan_source("b.cu", bad_lambda)
        self.assertEqual([(h.line, h.kind) for h in hits], [(2, "static_single_device_cache")])

        bad_scalar = (
            "int get_sms() {\n"
            "    static int sms = 0;\n"
            "    if (!sms) { int dev = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&sms, attr, dev); }\n"
            "    return sms;\n"
            "}\n"
        )
        hits = checker.scan_source("c.cuh", bad_scalar)
        self.assertEqual([(h.line, h.kind) for h in hits], [(2, "static_single_device_cache")])

        good_per_dev = (
            "void launch() {\n"
            "    static std::atomic<uint64_t> mask{0};\n"
            "    int dev = 0;\n"
            "    cudaGetDevice(&dev);\n"
            "    uint64_t bit = 1ULL << (dev & 63);\n"
            "    if (!(mask.load() & bit)) {\n"
            "        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);\n"
            "        mask.fetch_or(bit);\n"
            "    }\n"
            "}\n"
            "int get_sms() {\n"
            "    static int sms[64] = {};\n"
            "    int dev = 0; cudaGetDevice(&dev);\n"
            "    if (!sms[dev]) cudaDeviceGetAttribute(&sms[dev], attr, dev);\n"
            "    return sms[dev];\n"
            "}\n"
        )
        self.assertEqual(checker.scan_source("good.cuh", good_per_dev), [])

    def test_catches_int32_global_index_overflows_and_allows_64bit_and_small_tiles(self):
        bad_decl = (
            "__global__ void k(const float* in, float* out, int stride) {\n"
            "    const int pos = blockIdx.x;\n"
            "    const int idx = pos * stride;\n"
            "    out[idx + threadIdx.x] = in[idx + threadIdx.x];\n"
            "}\n"
        )
        hits = checker.scan_source("ov1.cu", bad_decl)
        self.assertEqual([(h.line, h.kind) for h in hits], [(3, "int32_index_overflow")])

        bad_ptr = (
            "__global__ void k(const unsigned short* x, unsigned short* out) {\n"
            "    const int col = blockIdx.x, row = blockIdx.y;\n"
            "    const unsigned short* xr = x + row * 8192;\n"
            "    out[row * 2048 + col] = xr[threadIdx.x];\n"
            "}\n"
        )
        hits = checker.scan_source("ov2.cu", bad_ptr)
        self.assertEqual([(h.line, h.kind) for h in hits], [(3, "int32_index_overflow"), (4, "int32_index_overflow")])

        good_64 = (
            "__global__ void k(const float* in, float* out, int stride, int D) {\n"
            "    const size_t pos = blockIdx.x;\n"
            "    const size_t idx = pos * stride;\n"
            "    out[idx + threadIdx.x] = in[(int64_t)pos * stride + threadIdx.x];\n"
            "    for (int m = 0; m < 16; ++m) out[m * D + threadIdx.x] = 0.0f;\n"
            "    const int tid = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    out[tid] = in[tid];\n"
            "}\n"
        )
        self.assertEqual(checker.scan_source("safe.cu", good_64), [])

    def test_allowlist_fail_closed_and_comment_stability(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "zig/kernels/cuda"
            kdir.mkdir(parents=True)
            cu = kdir / "k.cu"
            cu.write_text("__global__ void k(float* out, int stride) { int pos = blockIdx.x; out[pos * stride] = 0.0f; }\n")
            allow = root / "allow.json"
            found = checker.scan(root)
            self.assertEqual(len(found), 1)
            rows = [{"path": p, "kind": k, "fingerprint": fp, "count": n, "reason": "Pinned fatbin."}
                    for (p, k, fp), n in Counter(f.key() for f in found).items()]
            allow.write_text(json.dumps({"schema": 1, "entries": rows}))
            self.assertEqual(checker.check(root, allow)[1], [])

            cu.write_text("__global__ void k(float* out, int stride) { int pos = blockIdx.x; out[pos * stride] = 0.0f; } // comment\n")
            self.assertEqual(checker.check(root, allow)[1], [])

            cu.write_text(cu.read_text() + "void g() { cudaSetDevice(0); }\n")
            errs = checker.check(root, allow)[1]
            self.assertTrue(any("device0_hardcode" in e for e in errs), errs)

            cu.write_text("__global__ void k(float* out, int stride) { size_t pos = blockIdx.x; out[pos * stride] = 0.0f; }\n")
            stale = checker.check(root, allow)[1]
            self.assertTrue(any("count 0, allowed 1" in e for e in stale), stale)

            rows[0]["reason"] = ""
            allow.write_text(json.dumps({"schema": 1, "entries": rows}))
            with self.assertRaisesRegex(ValueError, "reason"):
                checker.check(root, allow)

    def test_repo_baseline_has_zero_device0_and_zero_violations(self):
        found, errors = checker.check(checker.ROOT, checker.ALLOW)
        self.assertEqual(errors, [])
        self.assertFalse(any(f.kind == "device0_hardcode" for f in found))
        for rel in ("tools/q4wide_dense_bench.cu", "tools/q4wide_fp8_bench.cu"):
            src = (checker.ROOT / rel).read_text(encoding="utf-8")
            self.assertEqual(checker.scan_source(rel, src, is_zig=False), [], f"finding left in {rel}")


if __name__ == "__main__":
    unittest.main()
