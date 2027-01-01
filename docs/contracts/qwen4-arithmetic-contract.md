# Qwen4 arithmetic and dispatch contract

This contract records the exact rounding, reduction, dispatch, and weight-scaling rules for Qwen4
(`qwen4_moe` / `qwen4_exp`, `qwen4_moe_text` / `qwen4_exp_text`, and `qwen4_moe_vision` /
`qwen4_exp_vision`) across CUDA and Metal on `main`. It pins every cross-path boundary noted in
issue `#6884` so backend optimizations remain bit-exact to their declared contract.

## 1. Canonical model type and CUDA dispatch boundary

Checkpoint configuration canonicalizes `qwen4_moe*` aliases to `qwen4_exp*` before dispatch in
[checkpoint_config.zig](../../zig/src/core/checkpoint_config.zig#L31-L40):

- `qwen4_moe` -> `qwen4_exp`
- `qwen4_moe_text` -> `qwen4_exp_text`
- `qwen4_moe_vision` -> `qwen4_exp_vision`

CUDA opening splits Qwen4 checkpoints between the Qwen4 CUDA engine and Flash Next's
`qwen4_moe_native` backend in [cuda_open.zig](../../zig/src/native/cuda_open.zig#L27-L58):

- `isFlashNextQwen4MoeOn`: routes 35B `qwen4_exp` / `qwen4_exp_text` NVFP4 checkpoints on Volta
  (`built_sm == 70`), and `isQwen4On` also yields NVFP4 or MLX-dense TFQ5 packs when
  `-Dflashnext-qwen4-moe` is enabled, as well as routed-EXL3 checkpoints matching
  `isFlashNextRoutedExl3`.
- `isQwen4On`: routes dense `qwen4` / `qwen4_text` plus 35B `qwen4_exp` checkpoints in TFP6,
  Qwen4 EXL3, UTQ, TFQ5 (non-MLX-dense), EXLR8, and non-Volta safetensors formats.

## 2. Per-operation arithmetic contract

### 2.1 Router top-k ordering and precision

- **Qwen4 EXLR8 / CUDA route** ([qwen4_moe_route.cuh](../../zig/kernels/cuda/qwen4_moe_route.cuh#L1-L45)):
  reads BF16 router logits, performs top-k insertion with NaN ordered first, finite values
  descending, and lower expert index retained on ties; writes BF16 normalized weights
  `__float2bfloat16(values[j] / sum)`.
- **Flash Next route** ([cuda_fp8_switch_test.zig](../../zig/src/families/flashnext/cuda_fp8_switch_test.zig#L1-L35)):
  routes in FP32 logits and weights; the 64-row FP8 expert switch is pinned for dispatch parity
  and host decode-vs-prompt bit equality across both `shape.flashnext` and `shape.qwen4_moe`.

### 2.2 Expert SwiGLU rounding points

Two distinct SwiGLU rounding contracts exist across CUDA expert kernels and must not be conflated:

- **BF16 SiLU node** ([experts.cuh](../../zig/kernels/cuda/experts.cuh#L51-L60)): rounds gate and
  up accumulators to BF16 (`gv = bf(g)`, `uv = bf(u)`), applies optional symmetric/upper clamp,
  computes `bf(gv / (1.f + expf(-gv))) * uv`, and rounds to BF16 on store.
- **FP32 SiLU epilogue** ([fp8_experts_parts.cuh](../../zig/kernels/cuda/fp8_experts_parts.cuh#L45-L71)):
  `EPI_SWIGLU_F32 = 4` rounds `g` and `u` to BF16, evaluates `g / (1.f + expf(-g)) * u` in FP32,
  and applies a single BF16 round on store via `__floats2bfloat162_rn`.

### 2.3 GDN single-source invariance

`qwen4_gdn.cu` is generated directly from `flashnext_gdn.cu` at build time in
[cuda_fatbin.zig](../../zig/build/cuda_fatbin.zig#L59-L63). Build-checked source invariance in
[source_test.zig](../../zig/src/families/qwen4/source_test.zig#L1-L25) pins that the generated
unit stays identical to the Flash Next GDN kernel while dispatching BF16 vs FP32 weight reads
explicitly through `weight_flags`.

### 2.4 FP8 weight-scale multiplication order

- **Metal weight-only** ([weight_only.h](../../zig/kernels/metal/core/weight_only.h#L35-L45)):
  format `3` (FP8) multiplies each dequantized weight by `p.global_scale` before dot accumulation
  (`tf_wo_fp8(w[at]) * p.global_scale`). Format `4` (FP4) applies `(tf_wo_fp4(code) * local_scale)
  * p.global_scale`.
- **CUDA FP8 experts** ([fp8_experts_parts.cuh](../../zig/kernels/cuda/fp8_experts_parts.cuh#L1-L44)):
  accumulates 128-element MMA tiles in FP32 and scales post-block into the running FP32
  accumulator before epilogue rounding.

## 3. Landed `#6884` same-token fixes verified on `main`

All four small same-token fixes listed in `#6884` are landed and pinned by
[test_qwen4_contract_pins.py](../../tools/test_qwen4_contract_pins.py):

1. **Last-row prompt LM head on CUDA and Metal**
   ([lanes_adapter.zig](../../zig/src/families/qwen4/lanes_adapter.zig#L246-L258)): skips unused
   intermediate prompt LM-head rows on `.cuda` and `.metal` when `l.e.trace == null` (`.none`
   before the final chunk, `.last` on the final chunk).
2. **Strict IEEE build catalog pin for Qwen4 CUDA units**
   ([cuda_kernels.zig](../../zig/build/cuda_kernels.zig#L361-L370)): `hasFastMathFlags` and
   `checkFastMathAllowlist` keep every Qwen4, FP8, BF16, EXL3, FITQ, `qmmf`, and `prompt16` unit
   strictly on IEEE compilation flags; any legacy TFQ allowlist entries may only shrink to empty
   (zero `--use_fast_math`) under the Zero-Lossy Pledge.
3. **Flash Next FP8 64-row switch parity test**
   ([cuda_fp8_switch_test.zig](../../zig/src/families/flashnext/cuda_fp8_switch_test.zig#L1-L35)):
   covers `shape.flashnext` and `shape.qwen4_moe` dispatch parity, host decode-vs-prompt bit
   equality, and a planted fault control.
4. **Pinned Qwen4 Ultra and V2b release tokenizer assets**
   ([qwen4_release_assets.zig](../../zig/src/server/qwen4_release_assets.zig#L6-L39)): SHA-256
   pins `config`, `tokenizer_config`, `ranks`, `fp8_ranks`, `tokenizer`, and `template` for
   35B Qwen4 checkpoints (`vocab_size == 248320`, `hidden_size == 2048`).
