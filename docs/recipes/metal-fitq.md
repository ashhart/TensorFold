# Metal FITQ kernel contract

The scalar Metal 3.2 FITQ stack reads TensorFold FITQ 1.0 file tiles directly.
It supports `t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`, and row-major `plain8`.
It is an isolated operator stack; family loaders do not select it automatically.
The container reader remains responsible for FITQ version, constants, hashes, extents and sign references.
The Metal planner additionally rejects unsupported records, rotations, malformed parts and dispatches.

`zig/src/metal/fitq_plan.zig` defines the 36-byte argument ABI and checked 256-byte-aligned buffer spans.
The spans hold contiguous expert payloads, FP16 row scales, input signs and output signs.
Each expert keeps its own scale and sign arrays. Batches require identical geometry, code, unit and rotations.
The planner accepts dense two-dimensional packed/plain8 records; other record kinds need their existing operators.
Rotations on either axis can be 1, 128, 256 or 512 and must divide that axis.

| Entry point | Buffers in index order | Dispatch |
| --- | --- | --- |
| `tf_metal_fitq_dequant` | payload, scales, arguments, U8 codes, FP32 weights | threads `[K,N,E]` |
| `tf_metal_fitq_rot_128/256/512` | FP32 input, signs, FP32 output, rotation arguments | groups `[count/block,1,1]` |
| `tf_metal_fitq_gemv_bf16` | payload, scales, input signs, output signs, BF16 input, BF16 output, arguments | groups `[N/rot_out,tokens,1]` |
| `tf_metal_fitq_moe_gemv_bf16` | dense buffers followed by U32 expert routes | groups `[N/rot_out,tokens,topk]` |

Every group has 128 threads. Buffers must be disjoint and remain alive until command completion.
Dequantization uses `dequantize` to check `experts * N * K`, U8 bytes and FP32 bytes before allocation.
Call `checkOutputs` with both available payload extents before encoding; short buffers are refused.
Its checked grid may round up because the kernel checks all three coordinates.
Standalone rotation counts must be positive multiples of the block size; `after=0` applies signs before the
transform and `after=1` applies signs afterward. Rotation arguments contain two U32 words: count and after.
Both GEMV entry points use at most 4096 bytes of static threadgroup storage, below the 32768-byte limit.
All six entry points reserve 128 threads in source, matching their launch records.
Pipeline reflection and static metal-tt compiler limits remain required.

Weights follow `fitq_decode.rows`: the centered code, FP32 unit multiplication, then FP16 row scale
multiplication, with a separate FP32 rounding at each operation. Plain8 omits the unit multiplication.
The input transform applies signs before ascending Sylvester butterfly stages and divides by the rounded
FP32 square root of the block size. Each output dot visits columns in increasing order, multiplying and
adding separately in FP32. The output transform applies signs after normalization. BF16 stores round to
nearest, ties to even; NaNs retain their upper payload and are made quiet.
Compile with safe math, precise FP32 functions and Metal language 3.2; the source disables contraction and
reassociation. FP64 `fitq_decode.original` is an optional reconstruction reference with different rounding.
FP32 rotation does not promise general byte equality with that FP64 reconstruction.

MoE input is `[tokens,K]`, routes are `[tokens,topk]`, and output is `[tokens,topk,N]`.
Repeated routes are legal. U32 maximum is an inactive route and writes positive zero to its whole output row.
Other out-of-range route IDs are rejected by the host contract. Route weights and expert combination belong
to the caller and do not introduce extra rounding into these independent expert projections.

Storage and residency accounting use checked U64 arithmetic. Admission includes compressed weights, KV,
activation buffers, runtime allocations and reserved headroom against both physical and recommended limits.
The host tests include a synthetic 35-billion-parameter mixed t3p5/plain8 geometry in the 15.9 GiB weight class.
This is a planning example for Qwen4-35B-A3B profiles, not a measured checkpoint footprint or context guarantee.
Compressed-only storage budgeting remains available even when expanded dequantization would overflow U64.
The planner does not allocate a full dequantized checkpoint or count unified memory twice as host and device RAM.

Run the isolated host checks with:

```sh
zig build -j2 test-metal-fitq-host test-metal-source-registry-host test-gradient-serving
```

The FITQ host target checks Debug and ReleaseFast arithmetic, validated container fixtures, all codes and
rotation sizes, routed/dense parity, buffer ABI, source registration, overflow and residency refusals.
It also compiles the device probes to an object without linking or executing Metal.
On an available Mac, the `kernel-contract` runner invokes the FITQ exact probes alongside its other checks.
The probes compare every decoded code and weight and the BF16 projections, with five repeats, unchanged
inputs and guard checks. Runtime, probes, reflection and static M1/M2 compiler limits use safe math,
precise FP32 functions and Metal 3.2; the cached metallib key includes its language and FP32-function flags.
A Linux host pass does not establish Metal compilation, GPU arithmetic, nonfinite device behavior, performance,
real-model token equality or hardware qualification. Obtain those receipts before selecting the operators
in a serving loader.
