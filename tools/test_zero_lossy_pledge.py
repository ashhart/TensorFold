"""Zero-lossy pledge regression suite across CUDA, Metal, HIP, XPU, Vulkan, and Zig.

Verifies pr_check_exact catches every prohibited lossy compiler flag, approximate
intrinsic, quantized KV scheme, skip/drop/evict/step-cache switch, and online
activation quantization knob across all backends while allowing all pre-quantized
bit-exact disk checkpoint formats, verbatim BF16/FP16 KV, lossless compression,
and mathematically lossless target-verified speculative decoding.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOLS_DIR = str(Path(__file__).resolve().parent)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import pr_check as pc
import pr_check_exact as gate

CYCLES = dict(
    cycle_base=0,
    cycle_head=0,
    new_cycle=0,
    closing_cycle=0,
    removed_cycle=0,
    unresolved=0,
    family_base=0,
    family_head=0,
    new_family=0,
    removed_family=0,
    allowed_family=0,
)

FAST_FLAG = 'fast-math compiler flag'
APPROX_FLAG = 'approximate-math compiler flag'
ZIG_FLOAT = 'Zig optimized float mode'
METAL_SWITCH = 'Metal fast-math switch'
METAL_MODE = 'Metal fast or relaxed math mode'
VULKAN_RELAXED = 'Vulkan or GLSL relaxed precision'
KV_LBL = 'KV cache quantization switch or scheme'
SKIP_LBL = 'layer skipping, early exiting, token pruning, expert dropping or step caching switch'
ACT_LBL = 'online activation quantization switch (8-bit activation matmul)'
CLANG_PRAGMA = 'clang fast floating-point pragma'
METAL_PRAGMA = 'Metal or C contraction pragma'
FMA_FLAG = 'FMA contraction compiler flag'
CUDA_INTR = 'CUDA approximate math intrinsic'
METAL_FAST = 'Metal fast-math function'
PTX_APPROX = 'PTX approximate or flush-to-zero instruction'
HIP_APPROX = 'HIP approximate math builtin'
OCL_NATIVE = 'OpenCL native or half-precision math function'


def labels(path, *lines, text=None, base=''):
    """Return zero-lossy error labels reported when `lines` are added to `path`."""
    body = '\n'.join(lines) + '\n' if text is None else text
    found = gate.zero_lossy_additions(path, list(enumerate(lines, 1)), body, frozenset(), base)
    return [msg.split(': added ', 1)[1].split(';', 1)[0] for _, msg in found]


def git(root, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    return subprocess.run(
        ['git', '-C', str(root), '-c', 'user.name=t', '-c', 'user.email=t@example.invalid', '-c', 'commit.gpgsign=false', *args],
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout.decode('utf-8', 'replace')


class ProhibitedLossyPatterns(unittest.TestCase):
    """Every prohibited lossy technique must be rejected across all supported backends."""

    def test_compiler_and_runtime_fast_math_flags(self):
        cases = (
            ('zig/build/cuda_kernels.zig', 'const flags = &.{ "-O3", "--use_fast_math" };', FAST_FLAG),
            ('zig/build/c_host.zig', 'const flags = &.{ "-O3", "-ffast-math" };', FAST_FLAG),
            ('zig/build/c_host.zig', 'const flags = &.{ "-Ofast" };', FAST_FLAG),
            ('zig/build/cuda_kernels.zig', 'const flags = &.{ "-O3", "--ftz=true" };', APPROX_FLAG),
            ('zig/build/cuda_kernels.zig', 'const flags = &.{ "-O3", "--prec-div=false" };', APPROX_FLAG),
            ('zig/build/cuda_kernels.zig', 'const flags = &.{ "-O3", "--prec-sqrt=false" };', APPROX_FLAG),
            ('zig/build/hip.zig', 'const flags = &.{ "-O2", "-fgpu-approx-transcendentals" };', APPROX_FLAG),
            ('zig/build/hip.zig', 'const flags = &.{ "-O2", "-munsafe-fp-atomics" };', APPROX_FLAG),
            ('zig/build/xpu.zig', 'const flags = "-O2 -cl-fast-relaxed-math";', APPROX_FLAG),
            ('zig/build/xpu.zig', 'const flags = "-O2 -cl-mad-enable";', APPROX_FLAG),
            ('zig/build/xpu.zig', 'const flags = "-O2 -cl-denorms-are-zero";', APPROX_FLAG),
            ('zig/build/cuda_kernels.zig', 'const flags = &.{ "-O3", "--fmad=true" };', FMA_FLAG),
            ('zig/build/hip.zig', 'const flags = &.{ "-O2", "-ffp-contract=on" };', FMA_FLAG),
            ('zig/src/core/math.zig', '    @setFloatMode(.optimized);', ZIG_FLOAT),
            ('zig/src/metal/library.zig', 'const m = MTLMathModeFast;', METAL_MODE),
            ('zig/src/metal/library.zig', 'const m = MTLMathModeRelaxed;', METAL_MODE),
            ('zig/src/metal/library.zig', 'objc.send(void, opts, "setMathMode:", .{@as(isize, 2)});', METAL_MODE),
            ('zig/src/metal/library.zig', 'objc.send(void, opts, "setFastMathEnabled:", .{true});', METAL_SWITCH),
            ('zig/kernels/vulkan/attn.comp', 'precision mediump float;', VULKAN_RELAXED),
            ('zig/kernels/vulkan/attn.comp', 'lowp vec4 acc = vec4(0.0);', VULKAN_RELAXED),
            ('zig/kernels/vulkan/attn.comp', '#pragma optionNV(fastmath on)', APPROX_FLAG),
            ('engines/vulkan_tf/src/spirv.zig', 'const mode = SpvFPRoundingMode.fp_fast_math_mode;', VULKAN_RELAXED),
            ('zig/kernels/metal/core/k.metal', '#pragma METAL fp contract(fast)', METAL_PRAGMA),
            ('zig/kernels/hip/k.hip', '#pragma clang fp contract(fast)', CLANG_PRAGMA),
            ('zig/kernels/xpu/k.cl', '#pragma OPENCL FP_CONTRACT ON', METAL_PRAGMA),
        )
        for path, line, want in cases:
            with self.subTest(path=path, line=line):
                self.assertIn(want, labels(path, line))

    def test_approximate_gpu_intrinsics_all_backends(self):
        cases = (
            ('zig/kernels/cuda/k.cu', '    return __expf(x);', CUDA_INTR),
            ('zig/kernels/cuda/k.cu', '    return __logf(x) + __fdividef(a, b);', CUDA_INTR),
            ('zig/kernels/cuda/k.cu', '    return __powf(x, y) + __sinf(x) + __cosf(x);', CUDA_INTR),
            ('zig/kernels/cuda/k.cuh', '    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));', PTX_APPROX),
            ('zig/kernels/cuda/k.cuh', '    asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));', PTX_APPROX),
            ('zig/kernels/cuda/k.cuh', '    asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));', PTX_APPROX),
            ('zig/kernels/cuda/k.cuh', '    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));', PTX_APPROX),
            ('zig/kernels/cuda/k.cuh', '    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));', PTX_APPROX),
            ('zig/kernels/metal/k.metal', '    return fast::exp(x);', METAL_FAST),
            ('zig/kernels/metal/k.metal', '    return metal::fast::rsqrt(x);', METAL_FAST),
            ('zig/kernels/metal/k.metal', '    return fast::divide(a, b);', METAL_FAST),
            ('zig/kernels/hip/k.hip', '    return __builtin_amdgcn_rcp(x);', HIP_APPROX),
            ('zig/kernels/hip/k.hip', '    return __builtin_amdgcn_rsq(x);', HIP_APPROX),
            ('zig/kernels/hip/k.hip', '    return __builtin_amdgcn_fdiv_fast(a, b);', HIP_APPROX),
            ('zig/kernels/hip/k.hip', '    return __ocml_native_exp_f32(x);', HIP_APPROX),
            ('zig/kernels/xpu/k.cl', '    return native_exp(x);', OCL_NATIVE),
            ('zig/kernels/xpu/k.cl', '    return native_divide(a, b) + native_recip(c);', OCL_NATIVE),
            ('zig/kernels/xpu/k.cl', '    return half_exp(x) + half_rsqrt(y);', OCL_NATIVE),
        )
        for path, line, want in cases:
            with self.subTest(path=path, line=line):
                self.assertEqual(labels(path, line), [want])

    def test_policy_and_allow_lossy_knobs(self):
        cases = (
            ('zig/src/server/cli.zig', '    const allow_lossy = true;', 'switch that permits loss'),
            ('zig/src/server/cli.zig', '    if (arg("--allow-lossy")) mode = 1;', 'switch that permits loss'),
            ('zig/src/platform/env.zig', '    const x = env("TF_GEMMA_LOSSY");', 'TF_ switch named for loss or approximation'),
            ('zig/src/platform/env.zig', '    const x = env("TF_CUDA_APPROX_ATTN");', 'TF_ switch named for loss or approximation'),
            ('zig/src/server/cli.zig', '    if (arg("--lossy-prefill")) return true;', 'CLI flag named for loss or approximation'),
            ('docs/design.md', 'Adds an opt-in lossy prefill mode for long prompts.', 'lossy policy (opt in or default off)'),
            ('docs/design.md', 'This kernel is non-bit-exact by design.', 'path that is not bit exact'),
        )
        for path, line, want in cases:
            with self.subTest(path=path, line=line):
                self.assertIn(want, labels(path, line))

    def test_quantized_kv_cache_switches_and_schemes(self):
        cases = (
            ('zig/src/families/demo/cache.zig', 'pub const kv_quant = true;'),
            ('zig/src/families/demo/cache.zig', 'pub const fp8_kv = true;'),
            ('zig/src/families/demo/cache.zig', 'pub const int8_kv = true;'),
            ('zig/src/families/demo/cache.zig', 'pub const q8_kv = true;'),
            ('zig/src/families/demo/cache.zig', 'pub const q4_kv = true;'),
            ('zig/src/families/demo/cache.zig', 'pub const cache_type_k = .q8_0;'),
            ('zig/src/families/demo/cache.zig', 'pub const cache_type_v = .q4_0;'),
            ('zig/src/families/demo/cache.zig', 'pub const kv_dtype = .fp8;'),
            ('zig/src/families/demo/cache.zig', 'pub const mode = manifold_kv;'),
            ('zig/src/families/demo/cache.zig', 'pub const mode = turboquant;'),
            ('zig/src/families/demo/cache.zig', 'pub const mode = polarquant;'),
            ('zig/src/families/demo/cache.zig', 'pub const mode = kivi;'),
            ('zig/src/families/demo/cache.zig', 'pub const mode = qjl;'),
            ('zig/kernels/hip/nemochonk/nc.hip', 'constexpr int kKvFp8 = 3;'),
            ('zig/src/server/cli.zig', 'const args = &.{ "--kv-cache", "fp8" };'),
            ('zig/src/platform/env.zig', 'const v = env("TF_DEMO_FP8_KV");'),
            ('zig/src/platform/env.zig', 'const v = env("TF_DEMO_KV_QUANT");'),
            ('zig/src/xpu/demo.zig', 'const v = env("XPU_KV_INT8");'),
            ('zig/src/xpu/demo.zig', 'const v = env("XPU_KV8");'),
        )
        for path, line in cases:
            with self.subTest(path=path, line=line):
                self.assertEqual(labels(path, line), [KV_LBL])

    def test_layer_skip_eviction_expert_drop_and_step_cache(self):
        cases = (
            ('zig/src/families/demo/fwd.zig', '    if (layer_skip) continue;'),
            ('zig/src/families/demo/fwd.zig', '    if (early_exit) break;'),
            ('zig/src/families/demo/moe.zig', '    if (drop_expert) continue;'),
            ('zig/src/families/demo/moe.zig', '    const k = expert_topp(logits);'),
            ('zig/src/families/demo/moe.zig', '    const k = adaptive_topk(logits);'),
            ('zig/src/families/demo/attn.zig', '    token_prune(cache);'),
            ('zig/src/families/demo/attn.zig', '    kv_evict(cache);'),
            ('zig/src/families/demo/attn.zig', '    snapkv(cache);'),
            ('zig/src/families/demo/attn.zig', '    h2o_evict(cache);'),
            ('zig/src/families/demo/attn.zig', '    streaming_llm(cache);'),
            ('zig/src/families/diffusion/run.zig', '    if (teacache) return cached;'),
            ('zig/src/server/cli.zig', '    const opt = .{ .name = "--moe-top-k", .value = "4" };'),
            ('zig/src/platform/env.zig', '    const v = env("TF_DEMO_LAYER_SKIP");'),
            ('zig/src/platform/env.zig', '    const v = env("TF_DEMO_EXPERT_TOPP");'),
            ('zig/src/platform/env.zig', '    const v = env("TF_DEMO_TEACACHE");'),
        )
        for path, line in cases:
            with self.subTest(path=path, line=line):
                self.assertEqual(labels(path, line), [SKIP_LBL])

    def test_online_w4a8_w8a8_and_a8_activation_quantization(self):
        cases = (
            ('zig/src/cuda/demo.zig', '    try launch_w4a8(x, w);'),
            ('zig/src/cuda/demo.zig', '    try launch_w8a8(x, w);'),
            ('zig/src/families/demo/fwd.zig', '    if (int8_prefill) return quant_step();'),
            ('zig/src/families/demo/fwd.zig', '    if (prefill_int8) return quant_step();'),
            ('zig/src/server/cli.zig', '    const args = &.{ "--prompt-precision", "int8" };'),
            ('zig/src/platform/env.zig', '    const v = env("TF_QWEN4_A8");'),
            ('zig/src/platform/env.zig', '    const v = env("TF_DEMO_W4A8");'),
            ('zig/src/platform/env.zig', '    const v = env("TF_DEMO_W8A8");'),
            ('zig/src/platform/env.zig', '    const v = env("TF_DEMO_INT8_PREFILL");'),
            ('zig/src/platform/env.zig', '    const v = env("TF_DEMO_INT8_DENSE");'),
            ('zig/src/platform/env.zig', '    const v = env("TF_DEMO_INT8_MOE");'),
            ('zig/src/platform/env.zig', '    const v = env("TF_DEMO_HC_INT8");'),
            ('zig/src/xpu/demo.zig', '    const v = env("XPU_A8_BITS");'),
            ('zig/src/xpu/demo.zig', '    const v = env("XPU_PREFILL_INT8");'),
        )
        for path, line in cases:
            with self.subTest(path=path, line=line):
                self.assertEqual(labels(path, line), [ACT_LBL])


class LegitimateBitExactAllowance(unittest.TestCase):
    """Bit-exact pre-quantized checkpoint formats, verbatim KV, lossless compression, and spec decode stay allowed."""

    def test_prequantized_disk_checkpoint_formats_allowed(self):
        cases = (
            ('zig/src/core/exl3_loader.zig', 'pub const fmt_exl3 = CheckpointFormat.exl3;'),
            ('zig/src/core/exlr8_loader.zig', 'pub const fmt_exlr8 = CheckpointFormat.exlr8;'),
            ('zig/src/core/fitq2_loader.zig', 'pub const fmt_fitq = .{ .fitq = true, .fitq2 = true };'),
            ('zig/src/core/utq_loader.zig', 'pub const fmt_utq = CheckpointFormat.utq_gs64;'),
            ('zig/src/core/gguf_loader.zig', 'pub const fmt_gguf = CheckpointFormat.gguf_q4_k;'),
            ('zig/src/core/mlx4_loader.zig', 'pub const fmt_mlx4 = CheckpointFormat.mlx_affine4;'),
            ('zig/src/core/mxfp4_loader.zig', 'pub const fmt_mxfp4 = CheckpointFormat.mxfp4;'),
            ('zig/src/core/nvfp4_loader.zig', 'pub const fmt_nvfp4 = CheckpointFormat.nvfp4;'),
            ('zig/src/core/fp8_weights.zig', 'pub const fp8_weight_e4m3 = WeightDtype.fp8_e4m3;'),
            ('zig/src/core/tfq6_loader.zig', 'pub const tfq_a16 = TfqActivation.a16;'),
        )
        for path, line in cases:
            with self.subTest(path=path, line=line):
                self.assertEqual(labels(path, line), [])

    def test_verbatim_kv_lossless_compression_and_speculative_decoding_allowed(self):
        cases = (
            ('zig/src/server/cli.zig', 'const kv_choices = &.{ "--kv-cache", "bf16" };'),
            ('zig/src/families/demo/cache.zig', 'pub const kv_dtype = .bf16;'),
            ('zig/src/families/demo/cache.zig', 'pub const kv_fp16 = true;'),
            ('zig/src/sessions/kv_compress.zig', 'pub const kv_compress_lossless = true;'),
            ('zig/src/sessions/kv_compress.zig', 'pub const codec = LosslessCodec.bitplane_zstd;'),
            ('zig/src/families/demo/spec.zig', 'pub const drafter = SpeculativeDFlash2.target_verified_0ulp;'),
            ('zig/src/hip/policy.zig', 'const draft_wmma = env("TF_HIP_DRAFT_WMMA");'),
            ('zig/src/core/kv_refusal.zig', 'const banned_kv_flags = .{ "fp8_kv", "int8_kv", "kv_quant", "layer_skip", "w4a8" };'),
            ('docs/pledge.md', 'TensorFold never allows fp8_kv, layer_skip, expert_drop, or opt-in lossy modes.'),
        )
        for path, line in cases:
            with self.subTest(path=path, line=line):
                self.assertEqual(labels(path, line), [])

    def test_exact_ieee_math_flags_and_intrinsics_allowed(self):
        cases = (
            ('zig/build/cuda_kernels.zig', 'const flags = &.{ "-O3", "--fmad=false" };'),
            ('zig/build/hip.zig', 'const flags = &.{ "-O2", "-ffp-contract=off" };'),
            ('zig/build/metal_targets.zig', 'const flags = &.{ "-O2", "-fmetal-math-mode=safe", "-fno-fast-math" };'),
            ('zig/src/core/math.zig', '    @setFloatMode(.strict);'),
            ('zig/src/metal/library.zig', 'objc.send(void, opts, "setMathMode:", .{@as(isize, 0)});'),
            ('zig/src/metal/library.zig', 'objc.send(void, opts, "setFastMathEnabled:", .{false});'),
            ('zig/kernels/cuda/k.cu', '    return __fdiv_rn(1.0f, __fsqrt_rn(__fmaf_rn(a, b, eps))) + expf(x) + __frcp_rn(z) + __frsqrt_rn(w);'),
            ('zig/kernels/metal/k.metal', '#pragma METAL fp contract(off)'),
            ('zig/kernels/metal/k.metal', '    return metal::precise::exp(x) + metal::precise::rsqrt(y);'),
            ('zig/kernels/xpu/k.cl', '#pragma OPENCL FP_CONTRACT OFF'),
            ('zig/kernels/xpu/k.cl', '    return exp(x) / (1.0f + sqrt(y));'),
        )
        for path, line in cases:
            with self.subTest(path=path, line=line):
                self.assertEqual(labels(path, line), [])


class EndToEndPledgeRatchet(unittest.TestCase):
    """Real pr_check.check() catches a multi-backend planted fault and clears once replaced with bit-exact code."""

    def test_planted_multibackend_fault_caught_then_cleared(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            git(root, 'init', '-q')
            base_files = {
                'tools/zig/lean_check.py': 'COMMENT = {}\ndef problems(_):\n    return []\n',
                'tools/zig/structure_check.py': f'def compare(_, __):\n    return [], {CYCLES!r}\n',
                'zig/kernels/cuda/demo.cu': '__device__ float act(float x) { return expf(x); }\n',
                'zig/kernels/metal/demo.metal': '#pragma METAL fp contract(off)\nfloat act(float x) { return metal::precise::exp(x); }\n',
                'zig/kernels/hip/demo.hip': '__device__ float act(float x) { return 1.0f / x; }\n',
                'zig/kernels/xpu/demo.cl': '#pragma OPENCL FP_CONTRACT OFF\nfloat act(float x) { return exp(x); }\n',
                'zig/kernels/vulkan/demo.comp': 'float act(float x) { return exp(x); }\n',
                'zig/src/families/demo/run.zig': 'pub fn step() bool { return true; }\n',
            }
            for rel, body in base_files.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(body, encoding='utf-8')
            git(root, 'add', '-A')
            git(root, 'commit', '-q', '-m', 'base')

            planted = {
                'zig/kernels/cuda/demo.cu': '__device__ float act(float x) { return __expf(x); }\n',
                'zig/kernels/metal/demo.metal': '#pragma METAL fp contract(off)\nfloat act(float x) { return fast::exp(x); }\n',
                'zig/kernels/hip/demo.hip': 'constexpr int kKvFp8 = 3;\n__device__ float act(float x) { return __builtin_amdgcn_rcp(x); }\n',
                'zig/kernels/xpu/demo.cl': '#pragma OPENCL FP_CONTRACT OFF\nfloat act(float x) { return native_exp(x); }\n',
                'zig/kernels/vulkan/demo.comp': 'precision mediump float;\nfloat act(float x) { return exp(x); }\n',
                'zig/src/families/demo/run.zig': 'pub fn step(layer_skip: bool) bool { _ = "TF_DEMO_A8"; return layer_skip; }\n',
            }
            for rel, body in planted.items():
                (root / rel).write_text(body, encoding='utf-8')
            found, _ = pc.check(root, 'HEAD')
            errs = [msg for sev, msg in found if sev == 'ERROR']
            self.assertEqual(len(errs), 8, errs)
            for needle in (CUDA_INTR, METAL_FAST, KV_LBL, HIP_APPROX, OCL_NATIVE, VULKAN_RELAXED, SKIP_LBL, ACT_LBL):
                self.assertTrue(any(needle in e for e in errs), f'missing {needle} in {errs}')

            exact = {
                'zig/kernels/cuda/demo.cu': '// EXL3/EXLR8/FITQ2/UTQ/NVFP4/MXFP4/FP8 disk weights served bit-exact\n__device__ float act(float x) { return expf(x); }\n',
                'zig/kernels/metal/demo.metal': '#pragma METAL fp contract(off)\n// MLX4/TFQ A16 + verbatim BF16 KV\nfloat act(float x) { return metal::precise::exp(x); }\n',
                'zig/kernels/hip/demo.hip': '__device__ float act(float x) { return 1.0f / x; }\n',
                'zig/kernels/xpu/demo.cl': '#pragma OPENCL FP_CONTRACT OFF\nfloat act(float x) { return exp(x); }\n',
                'zig/kernels/vulkan/demo.comp': 'float act(float x) { return exp(x); }\n',
                'zig/src/families/demo/run.zig': 'pub fn step() bool { const kv_compress_lossless = true; const spec_verify_0ulp = true; return kv_compress_lossless and spec_verify_0ulp; }\n',
            }
            for rel, body in exact.items():
                (root / rel).write_text(body, encoding='utf-8')
            found2, _ = pc.check(root, 'HEAD')
            errs2 = [msg for sev, msg in found2 if sev == 'ERROR']
            self.assertEqual(errs2, [])


if __name__ == '__main__':
    unittest.main()
