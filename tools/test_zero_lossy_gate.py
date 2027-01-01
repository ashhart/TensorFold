"""Zero-lossy gate: lossy, approximate and fast-math additions are ERRORs; exact code and prohibitions pass."""
from collections import Counter
import contextlib
import io
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import pr_check as pc
import pr_check_exact as gate

ROOT = Path(__file__).resolve().parents[1]
CYCLES = dict(cycle_base=0, cycle_head=0, new_cycle=0, closing_cycle=0, removed_cycle=0, unresolved=0,
              family_base=0, family_head=0, new_family=0, removed_family=0, allowed_family=0)
POLICY_LINES = {
    '// opt-in lossy INT8 prefill for long prompts': 'lossy policy',
    'Adds a default-off approximate softmax.': 'lossy policy',
    'Enable the lossy mode with the switch below.': 'named lossy or approximate',
    'a lossy shortcut for 16K-row chunks': 'named lossy or approximate',
    'an approximate mode for the indexer': 'named lossy or approximate',
    'uses the non-bit-exact head fold': 'not bit exact',
    '.allow_lossy = true,': 'permits loss',
    'const name = "TF_DSV41_LOSSY";': 'TF_ switch',
    'TF_QWEN4_APPROX_SOFTMAX=1 halves the cost': 'TF_ switch',
    'serve --lossy for speed': 'CLI flag',
    'tf serve --approx-attn': 'CLI flag',
    '// replaces it with an approximate mode above 16K rows': 'named lossy or approximate',
    'Long prompts are replaced by a lossy shortcut.': 'named lossy or approximate',
    'and reverts to the approximate mode on M3': 'named lossy or approximate',
}
FAST_LINES = {
    '.flags = &.{ "-O3", "--use_fast_math" },': 'fast-math compiler flag',
    'args = ["nvcc", "-use_fast_math"]': 'fast-math compiler flag',
    'static const char *kFlags = "-ffast-math";': 'fast-math compiler flag',
    'CFLAGS += -Ofast': 'fast-math compiler flag',
    'options.fastMathEnabled = true;': 'Metal fast-math switch',
    '[options setFastMathEnabled:YES];': 'Metal fast-math switch',
    '.fast_math = true,': 'fast-math switch',
    'options.mathMode = MTLMathModeFast;': 'fast or relaxed math mode',
    '.math_mode = .fast,': 'fast or relaxed math mode',
    '"math_mode": "relaxed",': 'fast or relaxed math mode',
    'b.fmt("-fmetal-math-mode=fast", .{}),': 'fast or relaxed math mode',
    'const mode = MathMode.fast;': 'fast or relaxed math mode',
    '@setFloatMode(.optimized);': 'Zig optimized float mode',
    '    @setFloatMode( .optimized );': 'Zig optimized float mode',
    'if (rows == 64) options.fastMathEnabled = true;': 'Metal fast-math switch',
    'while (std.mem.eql(u8, a, b)) cfg.fast_math = true;': 'fast-math switch',
    'if (n != 0) opts.math_mode = .fast;': 'fast or relaxed math mode',
    '.flags = &.{ "-O3", "-ftz=true" },': 'approximate-math compiler flag',
    'NVCC_FLAGS += -prec-div=false -prec-sqrt=false': 'approximate-math compiler flag',
    'args += ["-ffp-contract=fast"]': 'approximate-math compiler flag',
    'const opts = "-cl-fast-relaxed-math";': 'approximate-math compiler flag',
    '#pragma clang fp contract(fast)': 'clang fast floating-point pragma',
    '#pragma clang fp reassociate(on)': 'clang fast floating-point pragma',
    'const float y = __expf(x);': 'CUDA approximate math intrinsic',
    'return __fdividef(1.f, 1.f + __expf(-x));': 'CUDA approximate math intrinsic',
    'const float y = fast::exp(x);': 'Metal fast-math function',
    'out[i] = metal::fast::exp(v - m);': 'Metal fast-math function',
}
KV_LBL = 'KV cache quantization switch or scheme'
SKIP_LBL = 'layer skipping, early exiting, token pruning, expert dropping or step caching switch'
ACT_LBL = 'online activation quantization switch (8-bit activation matmul)'
RUNTIME_LOSSY_LINES = {
    'options.kv_quant = true;': KV_LBL, 'pub var fp8_kv: bool = false;': KV_LBL,
    'const m = .int8_kv;': KV_LBL, 'const m = .q8_kv;': KV_LBL, 'const m = .q4_kv;': KV_LBL,
    'const k = cache_type_k;': KV_LBL, 'const v = cache_type_v;': KV_LBL,
    'const cfg = .{ .manifold_kv = true };': KV_LBL, 'const use_turboquant = true;': KV_LBL,
    'const use_polarquant = true;': KV_LBL, 'const use_kivi = true;': KV_LBL, 'const use_qjl = true;': KV_LBL,
    'const flag = "--kv-cache fp8";': KV_LBL, 'const kv_dtype = "fp8";': KV_LBL,
    'const e = "TF_Q_FP8_KV";': KV_LBL, 'const e = "TF_Q_KV_QUANT";': KV_LBL,
    'options.layer_skip = true;': SKIP_LBL, 'pub var early_exit: bool = false;': SKIP_LBL,
    'fn drop_expert(i: u32) void {}': SKIP_LBL, 'fn token_prune(n: usize) void {}': SKIP_LBL,
    'const use_snapkv = true;': SKIP_LBL, 'const use_h2o_evict = true;': SKIP_LBL,
    'const use_teacache = true;': SKIP_LBL, 'const f = "--moe-top-k";': SKIP_LBL,
    'const m = .w8a8;': ACT_LBL, 'const m = .w4a8;': ACT_LBL,
    'const flag = "--prompt-precision int8";': ACT_LBL, 'const e = "TF_Q_W8A8";': ACT_LBL,
    'const e = "TF_Q_INT8_PREFILL";': ACT_LBL, 'pub var prefill_int8 = true;': ACT_LBL,
}
# Prose: passes in Markdown and as a comment in code.
EXACT_LINES = [
    '// strict zero-lossy policy: every served path stays bit-exact with main',
    '// Rejects opt-in lossy modes and any TF_*_LOSSY switch at startup.',
    'There is no lossy, approximate or output-altering mode, not even opt-in or default-off.',
    'zero-lossy modes only; a lossy path is rejected',
    'TF_FOO_LOSSY is rejected at startup with a named error.',
    'This drops the non-bit-exact INT8 fold.',
    'It replaces the lossy shortcut with the reference order.',
    'This removes approximate mode handling.', 'It drops the lossy shortcut.',
    'uses the order instead of an approximate mode',
    '// bit-exact and 0-ULP against the serial reference',
    'approximately 3x faster on M5 with identical bits',
    'test "#11577 prompt indexer: 805796615\'s library, bf16 Q and the ordered head sum, not the INT8 fma head fold" {',
    '    // #11577: 805796615\'s plan and act_quant beside the shared w2, then upCoded and down (no xdec here)',
]
# Code: passes in every C-family and Zig source (Python reads `//` as code, so it gets PY_EXACT_CODE).
EXACT_CODE = [
    'const out = kv_compress_lossless(src, dst);',
    'try std.testing.expectApproxEqAbs(@as(f32, 1.0), got, 1e-6);',
    'pub fn fastPath(rows: u32) bool { return rows <= 16; }',
    'const fast_math_allowlist = [_][]const u8{"tfq3"};',
    'options.fastMathEnabled = false;', '[options setFastMathEnabled:NO];', '.fast_math = false,',
    '.math_mode = .safe,', 'options.mathMode = MTLMathModeSafe;', '"-fno-fast-math",',
    '/// Exact legacy units built with `--use_fast_math`; every other unit stays off fast math.',
    '        if (std.mem.eql(u8, f, "--use_fast_math")) return true;',
    '    assert "--use_fast_math" not in flags',
    '    .{ .name = "x", .flags = &.{"-O3"} }, // never -ffast-math here',
    '@setFloatMode(.strict);', '#pragma clang fp contract(off)', '#pragma clang fp reassociate(off)',
    'const float y = metal::precise::exp(x);', 'const float y = expf(x);', 'return metal::exp(v);',
    'if (opts.fastMathEnabled == true) return error.FastMath;', 'if (mode == MTLMathModeFast) return error.Fast;',
    'if (std.mem.indexOf(u8, src, "@setFloatMode(.optimized)") != null) return error.Optimized;',
    'if (std.mem.eql(u8, f, "-ftz=true") or std.mem.eql(u8, f, "-prec-div=false")) return true;',
    '    assert "-ffp-contract=fast" not in flags',
    'if (std.mem.indexOf(u8, src, "metal::fast::exp(") != null) return error.Fast;',
    'try std.testing.expect(!std.mem.containsAtLeast(u8, src, 1, "__expf("));',
    'const l = loadExl3(path); const r = loadExlr8(path); const f = loadFitq2(path);',
    'const u = loadUtq(path); const m = loadMlx4(path); const w = loadFp8Weights(path);',
    'const p = loadMxfp4(path); const n = loadNvfp4(path); const t = w4a16_gate_up(x);',
    'const c = kv_compress_lossless_lbf11(src, dst);',
    'if (std.mem.eql(u8, flag, "--cache-type-k")) return error.Unsupported;',
    'if (mode == .fp8_kv) return error.Refused;',
    'if (std.mem.eql(u8, flag, "--teacache")) return error.Refused;',
    'if (o.get("kv_cache_quant_algo")) |v| if (v != .null) return error.Unsupported;',
    'const msg = "fp8_kv is refused; TensorFold keeps BF16 KV";',
    'const err = "--cache-type-k is unsupported in bit-exact mode";',
    'const x = onEarlyExit; const y = REACH_EARLY_EXIT_THRESH_F32;',
]
PY_EXACT_CODE = [
    'out = kv_compress_lossless(src, dst)', 'assert "--use_fast_math" not in flags',
    'self.assertIn("-ffast-math", first)',
    'flags = [f for f in flags if f != "-ffast-math"]',
    'if "-ffast-math" in flags: raise SystemExit("refusing -ffast-math")',
    'fast_math_allowlist = ("tfq3",)', '"""Every unit here is built without -ffast-math."""',
    'options.fast_math = False',
    'if "--cache-type-k" in flags: raise SystemExit("refused")',
    'assert "turboquant" not in opts and "w8a8" not in opts',
    '"""Never enable kv_quant, layer_skip, teacache or w4a8 in served paths."""',
]
# Every PR-added line still flagged in today's tree is an existing feature on main, not a gate false positive.
KNOWN_MAIN = Counter({
    ('CHANGELOG.md', 'lossy policy (opt in or default off)'): 1,
    ('CHANGELOG.md', 'mode or shortcut named lossy or approximate'): 1,
    ('CHANGELOG.md', 'lossy or approximate path behind a switch'): 1,
    ('docs/recipes/glm-5.3-flash-cuda.md', 'lossy or approximate path behind a switch'): 1,
    ('zig/src/platform/environment_clef_fast.zig', 'lossy or approximate path behind a switch'): 1,
    ('zig/build/exl3_combpost_host.zig', 'FMA contraction compiler flag'): 1,
    ('zig/build/cuda_kernels.zig', 'fast-math compiler flag'): 6,
    ('zig/build/metal_targets.zig', 'Metal fast or relaxed math mode'): 1,
    ('zig/build/xpu.zig', 'approximate-math compiler flag'): 1,
    ('zig/src/fabric/cxl_kv_pool.zig', 'switch that permits loss'): 2,
    ('zig/src/fabric/xkv1.zig', 'switch that permits loss'): 3,
    ('zig/src/platform/environment_qwen4_int8_prefill.zig', 'lossy policy (opt in or default off)'): 3,
})
# Main's own approximate math (COUNTED in the gate): the gate lets each file keep its count, never add to it.
COUNTED_MAIN = {
    'CUDA approximate math intrinsic': {
        'tools/clef2_cuda/delta_fused.cuh': 2, 'tools/glm_index_emulate/cuda_runtime.h': 1,
        'tools/zig/cuda_host/cuda_runtime.h': 1, 'zig/kernels/cuda/glm_dflash.cu': 3,
        'zig/kernels/cuda/glm_glue_rows.cuh': 1, 'zig/kernels/cuda/ideogram46_nvfp4_quant.cuh': 2,
        'zig/kernels/cuda/ideogram46_ops.cuh': 1, 'zig/kernels/cuda/ideogram46_vae.cu': 2,
        'zig/kernels/cuda/muse_glimmer/dflash2.cu': 1, 'zig/kernels/cuda/muse_glimmer/ops.cu': 1,
        'zig/kernels/cuda/muse_glimmer/ops_fused.cuh': 2, 'zig/kernels/cuda/nemochonk/nc_dflash2.cu': 2,
        'zig/kernels/cuda/qwen35.cu': 1, 'zig/kernels/cuda/qwen35_attn.cuh': 3,
        'zig/kernels/cuda/qwen35_attn_merge_wide.cuh': 1, 'zig/kernels/cuda/qwen35_draft.cu': 2,
        'zig/kernels/cuda/qwen35_draft_frame.cuh': 5, 'zig/kernels/cuda/qwen35_dspine.cuh': 1,
        'zig/kernels/cuda/qwen35_kv8.cu': 3, 'zig/kernels/cuda/qwen36_mtp.cu': 4,
        'zig/kernels/cuda/qwen_image.cu': 1, 'zig/kernels/cuda/qwen_image_nvfp4_fused.cuh': 2,
        'zig/kernels/cuda/qwen_image_nvfp4_quant.cuh': 1, 'zig/kernels/cuda/qwen_vision.cu': 2,
        'zig/kernels/cuda/ricursive_tp2_draft.cu': 8, 'zig/kernels/cuda/tfq3_common.cuh': 1,
        'zig/kernels/cuda/tfq3_pdl.cuh': 1, 'zig/kernels/cuda/window_rows.cuh': 6,
    },
    'Metal fast-math function': {
        'tools/zig/attention_pv.swift': 1, 'tools/zig/gen_glm_kernels.py': 2,
        'zig/kernels/metal/core/hc_boundary.metal': 3, 'zig/kernels/metal/core/prompt_attention_nax.metal': 3,
        'zig/kernels/metal/dory/glue_3.metal': 5, 'zig/kernels/metal/dory/glue_4.metal': 10,
        'zig/kernels/metal/dory/glue_5.metal': 6, 'zig/kernels/metal/dory/glue_6.metal': 9,
        'zig/kernels/metal/dory/prompt_attention_nax_0.metal': 6,
        'zig/kernels/metal/dory/prompt_attention_nax_1.metal': 5,
        'zig/kernels/metal/dory/prompt_attention_pre_m5_0.metal': 10,
        'zig/kernels/metal/dory/prompt_attention_pre_m5_1.metal': 13, 'zig/kernels/metal/flint/glue.metal': 5,
        'zig/kernels/metal/gemma4/glue.metal': 1, 'zig/kernels/metal/gemma4/prompt_attention.metal': 4,
        'zig/kernels/metal/glm/gemv_scores.metal': 2, 'zig/kernels/metal/glm/gemv_t.metal': 2,
        'zig/kernels/metal/glm/hc_expand_10.metal': 2, 'zig/kernels/metal/glm/kda_rows.metal': 2,
        'zig/kernels/metal/glm/moe_combine.metal': 2, 'zig/kernels/metal/glm/moe_down.metal': 2,
        'zig/kernels/metal/glm/moe_gateup.metal': 2, 'zig/kernels/metal/glm/moe_route.metal': 2,
        'zig/kernels/metal/glm/qmv.metal': 2, 'zig/kernels/metal/glm/router.metal': 2,
        'zig/kernels/metal/glm/sparse_attention.metal': 5, 'zig/kernels/metal/glm/sparse_nax.metal': 3,
        'zig/kernels/metal/idol/attention.metal': 2, 'zig/kernels/metal/idol/decoder.metal': 2,
        'zig/kernels/metal/idol/dino.metal': 2, 'zig/kernels/metal/inkling2_exl3/dflash2.metal': 3,
        'zig/kernels/metal/inkling2_exl3/dflash2_attn_fast.metal': 12,
        'zig/kernels/metal/inkling2_exl3/dflash2_fast.metal': 3,
        'zig/kernels/metal/inkling2_exl3/dflash2_fuse.metal': 1,
        'zig/kernels/metal/inkling2_exl3/dflash2_fuse_b.metal': 1, 'zig/kernels/metal/lfm2/lfm2.metal': 5,
        'zig/kernels/metal/lfm2/lfm2_attn_nax.metal': 2, 'zig/kernels/metal/llama/glue.metal': 4,
        'zig/kernels/metal/minimax_m3/attention_nax.metal': 2, 'zig/kernels/metal/minimax_m3/dspark.metal': 2,
        'zig/kernels/metal/minimax_m3/glue.metal': 3, 'zig/kernels/metal/mistral_contrastive/attn_nax.metal': 2,
        'zig/kernels/metal/nemochonk/dflash2.metal': 2, 'zig/kernels/metal/nemotron/attn_merge.metal': 1,
        'zig/kernels/metal/nemotron/attn_partial.metal': 3, 'zig/kernels/metal/nemotron/tree.metal': 5,
        'zig/kernels/metal/ops/sdpa.metal': 8, 'zig/kernels/metal/ops/softmax.metal': 7,
        'zig/kernels/metal/prefill/attention_nax.metal': 2, 'zig/kernels/metal/prefill/fn_attn.metal': 2,
        'zig/kernels/metal/prefill/qmm6_nax_b.metal': 2, 'zig/kernels/metal/qwen27/attention_mpp.metal': 10,
        'zig/kernels/metal/qwen27/attention_prompt.metal': 6,
        'zig/kernels/metal/qwen27/attention_prompt_sg.metal': 4, 'zig/kernels/metal/ricursive/dflash2.metal': 2,
        'zig/kernels/metal/ricursive/glue.metal': 2, 'zig/kernels/metal/spark25/glue.metal': 4,
        'zig/src/families/nemotron/simd_attention.zig': 1, 'zig/src/families/qwen27/simd_attention.zig': 2,
    },
    'clang fast floating-point pragma': {
        'zig/kernels/hip/glm_ocr/pointwise.hip': 2,
    },
    'PTX approximate or flush-to-zero instruction': {
        'zig/kernels/cuda/common/attn_tc.cuh': 1, 'zig/kernels/cuda/common/image_parts.cuh': 1,
        'zig/kernels/cuda/deepseek_v41/attn_cuda.cu': 1, 'zig/kernels/cuda/deepseek_v41/engram_fuse_dec.cuh': 1,
        'zig/kernels/cuda/deepseek_v41/kv_glue.cu': 1, 'zig/kernels/cuda/deepseek_v41/mhc_cuda.cu': 1,
        'zig/kernels/cuda/exl3_block/x3seg.cu': 1, 'zig/kernels/cuda/fitq_moe_u1.cuh': 1,
        'zig/kernels/cuda/glm_triton.cuh': 2, 'zig/kernels/cuda/inkling2/modelopt_check.cu': 1,
        'zig/kernels/cuda/ling_pattn.cuh': 1,
    },
    'HIP approximate math builtin': {
        'zig/kernels/hip/flashnext/sparse_vreg1.hpp': 1, 'zig/kernels/hip/glm_ocr/pointwise.hip': 2,
    },
    'OpenCL native or half-precision math function': {
        'zig/kernels/xpu/contract_inkling2_experts_upstream.cl': 3,
        'zig/kernels/xpu/contract_inkling2_glue_controls.cl': 1,
        'zig/kernels/xpu/contract_inkling2_loop_controls.cl': 1,
        'zig/kernels/xpu/contract_inkling2_prep_controls.cl': 2,
        'zig/kernels/xpu/flashnext/flashnext.cl': 9, 'zig/kernels/xpu/flashnext/fn_dflash2.cl': 3,
        'zig/kernels/xpu/flashnext/fn_mixers.cl': 6, 'zig/kernels/xpu/flashnext/fn_moe_head.cl': 2,
        'zig/kernels/xpu/flashnext/fn_qsa.cl': 4, 'zig/kernels/xpu/inkling2/experts_common.h': 3,
        'zig/kernels/xpu/qwen27/decode.cl': 4, 'zig/kernels/xpu/tfq6.cl': 1,
    },
    'Metal or C contraction pragma': {'zig/kernels/metal/inkling2/glue_dense.metal': 1} | {
        f'zig/kernels/metal/inkling2_exl3/{name}.metal': 1 for name in (
            'decode_aux_w9', 'decode_gnr_w10', 'experts_exl3_epi_zero', 'experts_exl3_pre_m5',
            'experts_exl3_prefill_epi_vec4', 'experts_exl3_prefill_slc', 'experts_exl3_swiglu_rot',
            'experts_exl3_units_b', 'router_prefill')},
}
# Main's clang contract(on) pragmas join the clang label.
COUNTED_MAIN['clang fast floating-point pragma'].update({'zig/kernels/metal/core/hc_boundary.metal': 1} | {
    f'zig/kernels/metal/glm/{name}.metal': 1 for name in (
        'ep', 'glue', 'hc_expand_10', 'kda_rows', 'moe_combine', 'moe_down', 'moe_gateup', 'moe_route', 'router')})
# div.full.f32 joins the PTX label: Triton's fp32 division, kept where main already uses it.
for _path in ('common/attn_tc.cuh', 'deepseek_v41/attn_cuda.cu', 'deepseek_v41/engram_fuse_dec.cuh',
              'deepseek_v41/mhc_cuda.cu', 'glm_triton.cuh'):
    _sites = COUNTED_MAIN['PTX approximate or flush-to-zero instruction']
    _sites['zig/kernels/cuda/' + _path] = _sites.get('zig/kernels/cuda/' + _path, 0) + 1
KNOWN_MAIN.update({(path, label): n for label, sites in COUNTED_MAIN.items() for path, n in sites.items()})
# Legacy runtime lossy sites already on main before stripping; the gate blocks every new addition and ratchets down.
_LEGACY_KV = {
    'engines/vulkan_tf/src/nemochonk_config.zig': 4, 'tools/bench/qwen_bytehinge.py': 1, 'tools/kv_budget.py': 1,
    'tools/zig/forced_path_qwen35.json': 1, 'zig/build/cuda_server_host.zig': 2,
    'zig/build/glm_family_host.zig': 1, 'zig/build/kv_fp8_host.zig': 5, 'zig/build/kv_fp8_prefix.cpp': 2,
    'zig/build/kv_fp8_tail.cpp': 7, 'zig/build/qwen_contract.zig': 1, 'zig/kernels/cuda/glm_glue_latent.cuh': 3,
    'zig/kernels/cuda/kv_fp8.cuh': 1, 'zig/kernels/cuda/qwen35_kv8.cu': 3, 'zig/src/core/fit_request.zig': 2,
    'zig/src/core/fluid/boot_card.zig': 1, 'zig/src/core/pipeline_registry.zig': 1,
    'zig/src/families/flashnext/kv8_contract.zig': 4, 'zig/src/families/glm/cuda_native.zig': 1,
    'zig/src/families/glm/cuda_ranks_explain.zig': 1, 'zig/src/families/ideogram46/cuda_model.zig': 3,
    'zig/src/families/inkling2/cuda_kv8.zig': 1, 'zig/src/families/inkling2/metal/kv8_global.zig': 1,
    'zig/src/families/nemochonk/config.zig': 4, 'zig/src/families/nemochonk/cuda/tfsnap_lane.zig': 3,
    'zig/src/families/qwen3_5/cuda_decide.zig': 2, 'zig/src/server/cli.zig': 1,
    'zig/src/xpu/b70_flash_attn_ref.zig': 3, 'zig/src/xpu/qwen27.zig': 2,
} | {f'zig/src/native/{n}.zig': 1 for n in (
    'cpu', 'cuda_produce', 'cuda_refusal', 'hip', 'metal', 'mistral_contrastive_metal', 'qwen3_metal', 'vulkan')}
_LEGACY_SKIP = {
    'zig/build/cuda_family_host.zig': 2, 'zig/build/cuda_server_host.zig': 1, 'zig/src/core/profile.zig': 2,
    'zig/src/families/deepseek_v41/aot_needs.zig': 1, 'zig/src/families/deepseek_v41/block.zig': 1,
    'zig/src/families/deepseek_v41/block_admission.zig': 1, 'zig/src/families/deepseek_v41/block_moe.zig': 2,
    'zig/src/families/deepseek_v41/cuda_format.zig': 1, 'zig/src/families/deepseek_v41/cuda_model.zig': 2,
    'zig/src/families/deepseek_v41/gate_decode_tp.zig': 1, 'zig/src/families/deepseek_v41/gate_kv.zig': 1,
    'zig/src/families/deepseek_v41/release_moe.zig': 1, 'zig/src/families/nemochonk/cuda/backend.zig': 8,
    'zig/src/families/nemochonk/cuda/backend_tp.zig': 2, 'zig/src/families/nemochonk/cuda/forward.zig': 1,
    'zig/src/families/nemochonk/cuda/forward_graphs.zig': 3, 'zig/src/families/nemochonk/cuda/head_screen_backend.zig': 1,
    'zig/src/families/nemochonk/cuda/layer.zig': 2, 'zig/src/families/nemochonk/cuda/serve_engine.zig': 5,
    'zig/src/families/nemochonk/cuda/target_round.zig': 1, 'zig/src/families/nemochonk/cuda/tp_identity.zig': 3,
    'zig/src/native/cuda_options.zig': 2, 'zig/src/native/cuda_refusal.zig': 1, 'zig/src/native/minimax_m3.zig': 1,
    'zig/src/platform/environment_dsv41_rules.zig': 1, 'zig/src/platform/environment_nemochonk.zig': 3,
    'zig/src/platform/environment_safe_rules.zig': 1, 'zig/src/server/cli.zig': 3,
}
_LEGACY_ACT = {
    'tools/unwired_island_check.py': 2, 'tools/xpu/a8_study.py': 1, 'tools/zig/cuda_common_allowlist.json': 1,
    'tools/zig/forced_path_qwen35.json': 2, 'zig/build/core_checks.zig': 10, 'zig/build/cuda_family_host.zig': 6,
    'zig/build/cuda_kernels.zig': 1, 'zig/build/kernel_contract.zig': 3, 'zig/build/metal_targets.zig': 1,
    'zig/build/qwen4.zig': 3, 'zig/build/xpu.zig': 1, 'zig/kernels/cuda/w4a8_normalize.h': 6,
    'zig/kernels/cuda/w4a8_prefill.cu': 12, 'zig/kernels/cuda/w4a8_quantize.cuh': 5, 'zig/kernels/cuda/w4a8_store.cuh': 6,
    'zig/kernels/metal/core/w4a8_nax.metal': 14, 'zig/kernels/metal/sources.zig': 1,
    'zig/src/core/contract/cuda_lane_pending.zig': 2, 'zig/src/core/contract/measurements/pending_133.zig': 2,
    'zig/src/core/contract/qwen_int8_tiles_records.zig': 4, 'zig/src/core/contract/registry_joins.zig': 1,
    'zig/src/core/contract/w4a8_metal_records.zig': 4, 'zig/src/core/pipeline_registry.zig': 1,
    'zig/src/core/profile.zig': 1, 'zig/src/core/w4a8_contract.zig': 2, 'zig/src/core/w4a8_nax.zig': 7,
    'zig/src/cuda/kernels.zig': 1, 'zig/src/cuda/root.zig': 1, 'zig/src/cuda/w4a8.zig': 5,
    'zig/src/families/muse_glimmer/hip/native.zig': 1, 'zig/src/families/qwen3_5/cuda_decide.zig': 3,
    'zig/src/families/qwen3_5/cuda_engine.zig': 1, 'zig/src/families/qwen3_5/cuda_host_embed.zig': 1,
    'zig/src/families/qwen3_5/cuda_prompt_int8.zig': 3, 'zig/src/families/qwen3_5/cuda_sm70_init.zig': 1,
    'zig/src/families/qwen4/limits_sources.zig': 1, 'zig/src/families/qwen4/metal_exl3.zig': 1,
    'zig/src/families/qwen4/metal_exl3_nax.zig': 11, 'zig/src/families/qwen4/metal_gpu.zig': 4,
    'zig/src/families/qwen4/metal_gpu_fast.zig': 12, 'zig/src/families/qwen4/metal_source_inventory.zig': 1,
    'zig/src/families/qwen4/qwen4.zig': 1, 'zig/src/native/cpu.zig': 1, 'zig/src/native/cuda_refusal.zig': 1,
    'zig/src/native/fit_qwen4.zig': 6, 'zig/src/native/metal.zig': 1, 'zig/src/native/qwen4_metal.zig': 1,
    'zig/src/native/vulkan.zig': 1, 'zig/src/platform/environment.zig': 1,
    'zig/src/platform/environment_qwen4_int8_prefill.zig': 10, 'zig/src/platform/environment_safe_rules.zig': 1,
    'zig/src/platform/environment_valid_cases.zig': 3, 'zig/src/platform/forced_path_switches_qwen35.zig': 1,
    'zig/src/xpu/forward.zig': 5, 'zig/src/xpu/load.zig': 1, 'zig/src/xpu/qwen27.zig': 17,
    'zig/src/xpu/qwen27_main.zig': 1, 'zig/tools/xpu/w4_ngen.cpp': 2, 'zig/tools/xpu/w4a8_prompt.hpp': 3,
}
for _lbl, _sites in ((KV_LBL, _LEGACY_KV), (SKIP_LBL, _LEGACY_SKIP), (ACT_LBL, _LEGACY_ACT)):
    KNOWN_MAIN.update({(path, _lbl): n for path, n in _sites.items()})
RESTORATIONS = ('bdc89e443c96fff2fe8f95420a62b8b77dff9eca',)
# The commit that added main's opt-in approximate Qwen4 INT8 prefill switches: the gate would have refused it.
CAUGHT = ('b8faffbe066a070da39278d1014b82f5a4b04302', 47)


def scan(path, *lines, text=None, removed=frozenset()):
    return gate.zero_lossy_additions(path, list(enumerate(lines, 1)), text, removed)


def git(root, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    return subprocess.run(['git', '-C', str(root), '-c', 'user.name=t', '-c', 'user.email=t@example.invalid',
                           '-c', 'commit.gpgsign=false', *args], env=env, check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout.decode('utf-8', 'replace')


def show(rev, name):
    """A file's text at `rev`, or None where it does not exist."""
    with contextlib.suppress(subprocess.CalledProcessError):
        return git(ROOT, 'show', f'{rev}:{name}')
    return None


def patch_findings(text, rev=None):
    """Replay a patch per file, removed non-test code lines as moves; `rev` gives each file's text and base."""
    sections = text.split('\ndiff --git ')
    removed = set().union(*(gate.removed_lines(s, s.split('\n', 1)[0].split(' b/', 1)[-1]) for s in sections[1:]))
    found = []
    for section in sections[1:]:
        name = section.split('\n', 1)[0].split(' b/', 1)[-1]
        added = list(pc.added_lines(section))
        if not any(gate.HINT.search(line) for _, line in added):
            continue
        body, base = (show(rev, name), show(rev + '^', name)) if rev else (None, None)
        found += gate.zero_lossy_additions(name, added, body, removed, base)
    return found


class Catches(unittest.TestCase):
    def test_every_policy_pattern_is_an_error_in_code_kernels_and_docs(self):
        for suffix in ('.zig', '.metal', '.cu', '.cuh', '.md'):
            for line, label in POLICY_LINES.items():
                with self.subTest(suffix=suffix, line=line):
                    found = scan('zig/src/a' + suffix, 'const ok = 1;', line)
                    self.assertEqual(len(found), 1)
                    self.assertEqual(found[0][0], 'ERROR')
                    self.assertTrue(found[0][1].startswith(f'zig/src/a{suffix}:2: added '))
                    self.assertIn(label, found[0][1])

    def test_every_fast_math_setting_is_an_error_in_build_and_kernel_sources(self):
        for suffix in ('.zig', '.metal', '.cu', '.cuh', '.mm', '.py', '.json'):
            for line, label in FAST_LINES.items():
                if suffix == '.py' and line.startswith('#'):
                    continue  # a Python comment, not a C pragma: see test_python_hash_lines_are_comments
                with self.subTest(suffix=suffix, line=line):
                    found = scan('zig/build/k' + suffix, line)
                    self.assertEqual([level for level, _ in found], ['ERROR'])
                    self.assertIn(label, found[0][1])
        self.assertEqual(len(scan('CMakeLists.txt', 'add_compile_options(-ffast-math)')), 1)

    def test_python_hash_lines_are_comments(self):
        self.assertEqual(scan('tools/a.py', '#pragma clang fp contract(fast)'), [])
        self.assertEqual(len(scan('tools/a.py', 'SRC = "#pragma clang fp contract(fast)"')), 1)

    def test_finding_names_the_location_and_rule_without_echoing_the_line(self):
        found = scan('zig/build/x.zig', '.fast_math = true, // secret-ish comment')
        self.assertEqual(found, [('ERROR', 'zig/build/x.zig:1: added fast-math switch; '
                                           'served paths stay bit-exact (zero-lossy rule)')])

    def test_counted_math_may_stay_or_move_in_its_file_but_never_grow(self):
        base = 'a\nconst float y = __expf(x);\nb\n'
        edited = 'a\nconst float y = __expf(x - m);\nb\n'
        line = (2, 'const float y = __expf(x - m);')
        self.assertEqual(gate.zero_lossy_additions('zig/kernels/cuda/k.cu', [line], edited, base=base), [])
        grown = edited + 'const float z = __expf(w);\n'
        found = gate.zero_lossy_additions('zig/kernels/cuda/k.cu', [line, (4, 'const float z = __expf(w);')], grown,
                                          base=base)
        self.assertEqual([m.split(': added ')[1].split(';')[0] for _, m in found],
                         ['CUDA approximate math intrinsic'] * 2)
        self.assertEqual(len(gate.zero_lossy_additions('zig/kernels/cuda/new.cu', [line], edited, base=None)), 1)
        self.assertEqual(len(gate.zero_lossy_additions('zig/kernels/cuda/k.cu', [line], edited)), 1)

    def test_one_line_with_two_kinds_reports_both(self):
        found = scan('zig/src/b.zig', '// opt-in lossy: TF_B_LOSSY=1')
        self.assertEqual(len(found), 2)

    def test_every_runtime_lossy_pattern_is_an_error_in_code_sources(self):
        for suffix in ('.zig', '.metal', '.cu', '.py', '.json'):
            for line, label in RUNTIME_LOSSY_LINES.items():
                with self.subTest(suffix=suffix, line=line):
                    found = scan('zig/src/k' + suffix, line)
                    self.assertEqual([level for level, _ in found], ['ERROR'])
                    self.assertIn(label, found[0][1])

    def test_argv_array_split_lossy_flags_are_caught(self):
        cases = (
            ('tools/run.py', 'cmd = ["serve", "--kv-cache", "fp8"]', KV_LBL),
            ('zig/src/run.zig', 'const a = &.{ "--kv-cache", "fp8" };', KV_LBL),
            ('tools/run.py', 'cmd = ["serve", "--prompt-precision", "int8"]', ACT_LBL),
            ('zig/build/k.zig', 'const f = &.{ "-O3", "--use_fast_math" };', 'fast-math compiler flag'),
        )
        for path, line, label in cases:
            with self.subTest(path=path, line=line):
                found = scan(path, line)
                self.assertEqual([level for level, _ in found], ['ERROR'])
                self.assertIn(label, found[0][1])

    def test_refusal_blocklists_pass_while_non_blocklists_and_fast_math_fail(self):
        ok_block = (
            'BANNED_FLAG_NAMES = frozenset({"kv-quant", "kv-evict", "layer-skip", "early-exit"})\n'
            'RETIRED_ENV_NAMES = frozenset({"TF_NEMOCHONK_ADAPTIVE_TOPK"})\n'
        )
        self.assertEqual(gate.zero_lossy_additions('tools/guard.py', list(enumerate(ok_block.splitlines(), 1)), ok_block), [])
        zig_ok = 'pub const retired_env_names = [_][]const u8{ "TF_NEMOCHONK_ADAPTIVE_TOPK", "kv-quant" };\n'
        self.assertEqual(gate.zero_lossy_additions('zig/src/guard.zig', [(1, zig_ok.strip())], zig_ok), [])
        for bad in (
            'ALLOWED_FLAG_NAMES = frozenset({"kv-quant", "layer-skip"})',
            'BANNED_ARGS = ["--kv-cache", "fp8"]',
            'BANNED_FLAGS = ["--use_fast_math"]',
            'BANNED_FLAG_NAMES = frozenset({"kv-quant"}); launch(BANNED_FLAG_NAMES)',
        ):
            with self.subTest(bad=bad):
                found = scan('tools/guard.py', bad)
                self.assertTrue(found and all(lvl == 'ERROR' for lvl, _ in found), found)


class NoFalsePositives(unittest.TestCase):
    def test_exact_code_and_prohibitions_pass_everywhere(self):
        for suffix, comment in (('.zig', '// '), ('.metal', '// '), ('.cu', '// '), ('.cuh', '// '), ('.py', '# ')):
            for line in EXACT_LINES:
                with self.subTest(suffix=suffix, line=line):
                    self.assertEqual(scan('zig/src/a' + suffix, comment + line.lstrip('/ ')), [])
        for suffix, lines in (('.md', EXACT_LINES + EXACT_CODE + PY_EXACT_CODE), ('.zig', EXACT_CODE),
                              ('.metal', EXACT_CODE), ('.cu', EXACT_CODE), ('.cuh', EXACT_CODE), ('.py',
                                                                                                  PY_EXACT_CODE)):
            for line in lines:
                with self.subTest(suffix=suffix, line=line):
                    self.assertEqual(scan('zig/src/a' + suffix, line), [])

    def test_documentation_may_name_fast_math_flags(self):
        self.assertEqual(scan('docs/cuda.md', 'TFQ3 is built with `--use_fast_math`; nothing else is.'), [])

    def test_test_sources_and_zig_test_blocks_may_plant_refused_forms(self):
        for path in ('tools/test_x.py', 'tools/tests/test_y.py', 'zig/tests/z.zig', 'zig/src/a_test.zig',
                     'tools/zig/b_test.py'):
            self.assertEqual(scan(path, '.allow_lossy = true,', '"--use_fast_math"', 'TF_X_LOSSY'), [])
        text = 'const a = 1;\ntest "planted" {\n    const f = &.{ "--use_fast_math" };\n}\nconst b = 2;\n'
        self.assertEqual(gate.zero_lossy_additions('zig/build/k.zig', [(3, text.splitlines()[2])], text), [])
        self.assertEqual(len(gate.zero_lossy_additions('zig/build/k.zig', [(5, '.fast_math = true,')], text)), 1)

    def test_a_moved_line_is_not_new(self):
        line = '    .{ .name = "tfq3", .flags = &.{ "-O3", "--use_fast_math" }, .min_sm = 80 },'
        self.assertEqual(scan('zig/build/split.zig', line, removed={line.strip()}), [])
        self.assertEqual(len(scan('zig/build/split.zig', line)), 1)

    def test_removed_lines_reads_only_removals(self):
        diff = '--- a/f\n+++ b/f\n@@ -1,2 +1 @@\n-  gone  \n-other\n+kept\n'
        self.assertEqual(gate.removed_lines(diff), {'gone', 'other'})
        self.assertEqual(gate.removed_lines(diff, 'zig/build/a.zig'), {'gone', 'other'})
        self.assertEqual(gate.removed_lines(diff, 'tools/tests/test_a.py'), set())

    def test_this_gate_and_its_contributing_rule_do_not_flag_themselves(self):
        for name in ('tools/pr_check_exact.py', 'tools/pr_check_lexer.py', 'tools/pr_check.py', 'CONTRIBUTING.md',
                     'docs/ci.md', 'docs/pr/SKILL.md', 'docs/quality-receipts.md', 'AGENTS.md'):
            text = (ROOT / name).read_text(encoding='utf-8')
            self.assertEqual(gate.zero_lossy_additions(name, list(enumerate(text.splitlines(), 1)), text), [], name)


class Replays(unittest.TestCase):
    def test_whole_tree_as_if_added_finds_only_known_main_features(self):
        try:
            names = git(ROOT, 'ls-files', '-z').split('\0')
        except (OSError, subprocess.CalledProcessError):
            self.skipTest('not a Git checkout')
        found = Counter()
        for name in filter(None, names):
            path = ROOT / name
            if not path.is_file() or path.is_symlink() or path.stat().st_size > 4_000_000:
                continue
            data = path.read_bytes()
            if b'\0' in data[:8192]:
                continue
            text = data.decode('utf-8', 'replace')
            for _, message in gate.zero_lossy_additions(name, list(enumerate(text.splitlines(), 1)), text):
                found[(name, message.split(': added ', 1)[1].split(';', 1)[0])] += 1
        self.assertFalse(found - KNOWN_MAIN, 'new findings in the tree are gate false positives or new lossy paths')

    def test_exactness_restorations_in_history_replay_clean(self):
        for commit in RESTORATIONS:
            with self.subTest(commit=commit[:10]):
                try:
                    text = git(ROOT, 'show', '--format=', '--unified=0', '--no-ext-diff', commit)
                except (OSError, subprocess.CalledProcessError):
                    self.skipTest('restoration commit not in this clone')
                self.assertEqual(patch_findings('\n' + text, commit), [])

    def test_history_commit_that_added_an_approximate_mode_is_caught(self):
        commit, count = CAUGHT
        try:
            text = git(ROOT, 'show', '--format=', '--unified=0', '--no-ext-diff', commit)
        except (OSError, subprocess.CalledProcessError):
            self.skipTest('commit not in this clone')
        found = patch_findings('\n' + text, commit)
        self.assertEqual(len(found), count)
        self.assertTrue(all(level == 'ERROR' and ('lossy policy' in message or ACT_LBL in message)
                            for level, message in found))

    @unittest.skipUnless(os.environ.get('ZERO_LOSSY_REPLAY_PATCH'), 'set ZERO_LOSSY_REPLAY_PATCH to a patch file')
    def test_external_patch_replays_clean(self):
        text = Path(os.environ['ZERO_LOSSY_REPLAY_PATCH']).read_text(encoding='utf-8', errors='replace')
        self.assertGreater(text.count('\ndiff --git '), 0)
        self.assertEqual(patch_findings(text), [])


class PlantedControl(unittest.TestCase):
    PLANTS = {
        'options.fastMathEnabled = true;': 'Metal fast-math switch',
        '// opt-in lossy prefill': 'lossy policy (opt in or default off)',
        'const flag = "TF_DSV41_LOSSY";': 'TF_ switch named for loss or approximation',
        '@setFloatMode(.optimized);': 'Zig optimized float mode',
        'if (rows == 64) options.fastMathEnabled = true;': 'Metal fast-math switch',
        '// replaces it with an approximate mode above 16K rows': 'mode or shortcut named lossy or approximate',
        'const src = "y = metal::fast::exp(x);";': 'Metal fast-math function',
        'const k = "__expf(x)";': 'CUDA approximate math intrinsic',
        'const p = "#pragma clang fp contract(fast)";': 'clang fast floating-point pragma',
        'pub var fp8_kv: bool = false;': KV_LBL,
        'const cache_type_k = "q8_0";': KV_LBL,
        'const use_turboquant = true;': KV_LBL,
        'options.layer_skip = true;': SKIP_LBL,
        'const cfg = .{ .teacache = true };': SKIP_LBL,
        'const m = .w8a8;': ACT_LBL,
    }

    def test_planted_lines_fail_pr_check_with_the_exact_error_line(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            git(root, 'init', '-q')
            (root / 'tools/zig').mkdir(parents=True)
            (root / 'tools/zig/lean_check.py').write_text('COMMENT = {}\ndef problems(_):\n    return []\n')
            (root / 'tools/zig/structure_check.py').write_text(f'def compare(_, __):\n    return [], {CYCLES!r}\n')
            (root / 'zig/src').mkdir(parents=True)
            (root / 'zig/src/a.zig').write_text('const x = 1;\n')
            git(root, 'add', '-A')
            git(root, 'commit', '-q', '-m', 'base')
            clean, _ = pc.check(root, 'HEAD')
            self.assertEqual([f for f in clean if f[0] == 'ERROR'], [])
            for line, label in self.PLANTS.items():
                with self.subTest(line=line):
                    (root / 'zig/src/a.zig').write_text('const x = 1;\n' + line + '\n')
                    found, counts = pc.check(root, 'HEAD')
                    expected = f'zig/src/a.zig:2: added {label}; served paths stay bit-exact (zero-lossy rule)'
                    self.assertEqual([f for f in found if f[0] == 'ERROR'], [('ERROR', expected)])
                    out = io.StringIO()
                    with patch.object(pc, 'check', return_value=(found, counts)), contextlib.redirect_stdout(out):
                        self.assertEqual(pc.main([]), 1)
                    self.assertIn('ERROR: ' + expected + '\n', out.getvalue())
                    self.assertIn('1 error(s)', out.getvalue())


if __name__ == '__main__':
    unittest.main()
