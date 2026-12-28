# Metal FITQ 2.0 kernel contract

The scalar Metal 3.2 FITQ 2.0 stack reads TensorFold FITQ 2.0 input-major `[K/16, N/16, W]` tiles directly.
It supports all 16 FITQ 2.0 codes (`fq0p5`, `fq0p75`, `fq1`, `fq1p25`, `fq1p5`, `fq1p75`, `fq2`, `fq2p5`,
`fq3`, `fq3p5`, `fq4`, `fq4p5`, `fq5`, `fq5p5`, `fq6`, and row-major `plain8`).
The container reader remains responsible for FITQ 2.0 version, constants, hashes, extents and sign references.
The Metal planner additionally validates every descriptor, alignment, stride, route table and buffer extent
before any GPU dispatch.

`zig/src/metal/fitq2_plan.zig` defines the 64-byte `tf_fitq2_desc` mixed-code descriptor ABI alongside the
32-byte `tf_fitq2_call`, 16-byte `tf_fitq2_rot_call` and 16-byte `tf_fitq2_mix_call` dispatch parameter structs.
Descriptors address a shared weights buffer via byte offsets for payload tiles (or `plain8` bytes),
normal-positive FP32 row scales (`float[n]`), input signs (`uint[(k+31)/32]`) and output signs
(`uint[(n+31)/32]`).
Mixed-code experts can share one descriptor array as long as `n`, `k`, `rot_out` and `flags` match across
active experts in a routed launch; each expert carries its own `code`, `unit`, payload offset, scale offset
and sign offsets.
Rotations on either axis can be 1, 128, 256 or 512 and must divide that axis.

| Entry point | Buffers in index order | Static TG bytes | Dispatch |
| --- | --- | --- | --- |
| `tf_metal_fitq2_dequant` | weights, descs, U8 codes, FP32 weights, U32 desc_idx | 0 | groups `[(K+127)/128, N, 1]` |
| `tf_metal_fitq2_rot_in_bf16` | BF16 input, U32 signs, FP32 output, rot_call | 2048 | groups `[K/rot_in, tokens, 1]` |
| `tf_metal_fitq2_dense_bf16` | weights, descs, input (BF16 or FP32), BF16 output, call | 4096 | groups `[N/rot_out, (tokens+7)/8, 1]` |
| `tf_metal_fitq2_moe_bf16` | weights, descs, input, BF16 output, U32 routes, call | 2048 | groups `[N/rot_out, tokens, topk]` |
| `tf_metal_fitq2_moe_gu_swiglu_bf16` | weights, descs, rotated FP32 input, BF16 output, U32 routes, call | 4096 | groups `[N/rot_out, tokens, topk]` |
| `tf_metal_fitq2_moe_mix_bf16` | BF16 experts, BF16 weights, BF16 shared, BF16 gate, BF16 out, mix_call | 0 | groups `[(hidden+127)/128, tokens, 1]` |

Every group uses 128 threads and declares `[[max_total_threads_per_threadgroup(128)]]` in source, matching
`zig/src/core/contract/fitq2_metal_records.zig`.
All six entry points use at most 4096 bytes of static threadgroup memory, well below Apple's 32768-byte limit.
Buffers must be disjoint and remain alive until command completion.
`validateDequantDispatch`, `validateRotDispatch`, `validateDenseDispatch`, `validateMoeDispatch` and
`validateMixDispatch` perform overflow-checked U64 byte-bound and geometry checks (including `max_dim = 0xFFFF_FC00`)
before encoding, and all shader column loops use 64-bit `ulong` counters to prevent 32-bit increment wrap.

## Exact FP32 rounding order

All six kernels live in `zig/kernels/metal/core/fitq2_kernels.metal`, disable FP contraction and
reassociation (`#pragma clang fp contract(off)` and `#pragma clang fp reassociate(off)`), and compile with
safe math, precise FP32 functions and Metal language 3.2.

- **Dequantization:** `(float(q) - centre[code])` is scaled via `tf_fitq2_scale`: `(val * unit) * s_row[r]`
  for trellis codes `0..14`, and `val * s_row[r]` for `plain8` (code 15), with separate FP32 roundings.
- **Input rotation (`rot_in_bf16` and inline dense/MoE):** widens BF16 to FP32, applies `sign_in` before
  ascending Sylvester butterfly stages, and divides by the rounded FP32 square root (`tf_fitq2_root`:
  `0x413504F3` for 128, `16.0` for 256, `0x41B504F3` for 512).
- **Dense and MoE dot products:** accumulate `(float(q) - centre) * x_rot[col]` in strict ascending column
  order `0..K-1` in FP32 with no contraction, factoring `unit` and `s_row[row]` once per output row via
  `tf_fitq2_scale`. Output rotation applies ascending Sylvester FWHT, divides by `tf_fitq2_root(rot_out)`,
  applies `sign_out` afterward, and rounds to BF16 (round to nearest, ties to even; NaNs preserve upper
  payload and are made quiet).
- **Row invariance:** `tf_metal_fitq2_dense_bf16` tiles up to 8 tokens per threadgroup (`M_TILE=8`) while
  keeping each token's reduction order identical between `M=1` and batched `M>1`.
- **Routed MoE and SwiGLU:** `flag_input_rotated` (bit 0) selects pre-rotated FP32 input; `flag_slot_input`
  (bit 1) indexes per-`(token, slot)` inputs for `down_proj`. Route ID `0xFFFFFFFF` is an inactive route that
  writes exact positive zero (`0x0000`) to its entire output row. Fused `moe_gu_swiglu_bf16` rounds gate and
  up outputs to BF16, computes `ex = precise::exp(-abs(g_bf))`, `silu_f = (g_bf < 0 ? g_bf * ex : g_bf) / (1 + ex)`,
  rounds `silu_f` to BF16, and stores `bf16(silu_bf * u_bf)`. `moe_mix_bf16` accumulates BF16-rounded
  `expert * weight` products in FP32, rounds the sum and `shared * bf16(sigmoid(gate))` to BF16, and stores
  their BF16 sum. Apple GPU hardware flushes subnormal FP32 `precise::exp` outputs (`< 2^-126`) to `+0.0`;
  `zig/src/metal/fitq2_oracle.zig` mirrors this flush-to-zero behavior so all six kernels match at 0-ULP.

## Verification and platform coverage

Run the isolated host checks (Debug and ReleaseFast oracle parity, ABI layout, refusals, compile-only check
of device probes, runtime source registry, and launch map) with:

```sh
zig build test-metal-fitq2-host test-metal-fitq-host test-metal-source-registry-host test-gradient-serving
```

Run the live Metal device Gates 1-5 contract suite (non-finite, 5 repeats, served/edge shapes, FP32 sum
discrimination, six planted shader controls, pipeline reflection, and offline M1/M2 compiler-limit checks) via:

```sh
zig build tf-kernel-contract -Dcpu=apple_m1
./zig-out/bin/tf-kernel-contract --only "Metal FITQ2" --offline /tmp/fitq2-offline
```

Hardware qualification: device exactness and pipeline reflection were measured on Apple M5 Ultra, and
offline `metal-tt` static compiler limits were checked for M1 (`applegpu_g13*`) and M2 (`applegpu_g14*`).
A host-only pass on Linux does not establish live Metal GPU execution or hardware qualification.
