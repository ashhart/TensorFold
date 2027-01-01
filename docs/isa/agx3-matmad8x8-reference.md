# Apple AGX3 Matrix Unit (`matmad8x8`) Design Reference: `G17G` vs `G18G`

This clean-room architectural reference documents hardware scheduling, scoreboard wait-slot,
and operand-chain design considerations for Apple Silicon AGX3 matrix instructions
(`f16matmad8x8` and `f32matmad8x8`) across `G17G` (M5 / AGX3C) and `G18G` (M6 / AGX3D).
It guides TensorFold kernel authors targeting bit-exact Metal 4 NAX
(`zig/src/metal/device.zig`, `zig/kernels/metal/`) and Vulkan cooperative-matrix paths
(`engines/vulkan_tf`). Runtime lossy activation quantization is not admitted under the
Zero-Lossy Pledge.

## Qualification Status

- **Verified in-repo interfaces:** `device.generation()` (`applegpu_gN*` parsing) and
  `device.tensorUnits()` (`generation() >= 17`) in `zig/src/metal/device.zig`, Metal 4 NAX
  XOR-swizzled staging patterns, and the 5-gate kernel contract in
  `zig/src/core/contract/`.
- **Architecture design targets pending silicon measurement:** The `G17G` (AGX3C) vs `G18G`
  (AGX3D) wait-slot depths, operand-chain latency behavior, `4-8` tile interleaving sweet spots,
  and Vulkan cooperative-matrix occupancy heuristics below are engineering design targets and
  must be confirmed by hardware profiling receipts and Gate 1-5 qualification before default
  promotion on each generation.

## 1. Architecture Generation Mapping

TensorFold detects Apple GPU generations via `device.generation()` (`applegpu_gN*` architecture
strings in `zig/src/metal/device.zig`):

| Family | Architecture String | AGX Revision | Matrix Execution Tier |
|---|---|---|---|
| M1 - M4 | `applegpu_g13*` .. `applegpu_g16*` | AGX1 / AGX2 | Simdgroup 8x8 matrix (`TF_SIMD_FRAGS`) |
| M5 | `applegpu_g17*` (`G17G` / `G17S` / `G17D`) | AGX3C | Metal 4 NAX tensor units (`f16/f32matmad8x8`) |
| M6 | `applegpu_g18*` (`G18G` / `G18S` / `G18D`) | AGX3D | Deeper AGX3 matrix pipe and operand-chain overlap |

Both `G17G` and `G18G` satisfy `device.tensorUnits()` (`generation() >= 17`) and expose native
8x8 matrix multiply-accumulate units alongside the vector ALU pipe.

## 2. Precision Semantics and TensorFold Gate 4 Exactness

1. **`f32matmad8x8` (FP32 accumulator) is mandatory for bit-exact reductions:**
   - TensorFold's Gate 4 (`zig/src/core/contract/`) verifies integer stress sums to prove no
     hidden FP16 accumulator truncation occurs across K-loops.
   - Kernels summing pre-quantized checkpoint weights (W4A16, BF16/FP16 activations) MUST target
     FP32 accumulators (`f32matmad8x8` / `float` cooperative-matrix C/D tiles), never FP16
     accumulators (`f16matmad8x8` outputting FP16 C tiles) on served exact paths. Runtime lossy
     activation quantization is retired under the Zero-Lossy Pledge.
2. **`f16matmad8x8` role:**
   - Useful only where exact FP16-in / FP32-acc lowering is verified or in non-target draft-side
     scoring where the target model verifies every output token verbatim.
   - Never enable `fast_math` or cross-K algebraic reassociation: repeated runs must stay
     bit-identical across every tile edge (Gate 2 and Gate 3).

## 3. Scoreboard Wait-Slot Scheduling (`G17G` vs `G18G`)

AGX3 executes matrix multiply-accumulate operations asynchronously behind hardware scoreboard
wait slots rather than stalling the issuing simdgroup immediately:

1. **Explicit Wait-Slot Retirement:**
   - Issuing a `matmad8x8` consumes source operand registers (A, B) and writes an accumulator
     register group (C/D) tracked by a wait-slot tag.
   - Reading an accumulator before its wait slot retires, or overwriting source A/B registers
     before the matrix pipe has latched them, introduces a RAW/WAR hazard that either inserts
     a full pipeline drain stall or corrupts results if mis-scheduled.
2. **Double-Buffered Register Ping-Pong:**
   - Partition each K-loop iteration into two independent operand register banks (`A0/B0` and
     `A1/B1`) paired with distinct wait-slot groups.
   - Overlap threadgroup loads (`threadgroup` -> `A1/B1`) and scale/bias dequantization on the
     vector ALU while `matmad8x8` retires `A0/B0` into independent accumulator tiles.
3. **`G17G` (AGX3C) vs `G18G` (AGX3D) Operand-Chain Considerations:**
   - **`G17G` (AGX3C):** Sensitive to back-to-back dependent `matmad8x8` instructions targeting
     the same accumulator tile (`C0 += A*B; C0 += A'*B'`). Tight dependent chains expose
     accumulator write-back latency and starve issue slots unless at least `2x2` (4) or `4x2`
     (8) independent 8x8 accumulator tiles are interleaved per simdgroup.
   - **`G18G` (AGX3D):** Supports deeper in-flight matrix queueing and stricter wait-slot
     discipline across chained operand groups. Kernels tuned only for short `G17G` chains can
     either under-utilize `G18G` issue width (too few independent accumulators) or spill
     registers on `G17G` (too many live operand banks simultaneously).
   - **Portable Sweet Spot:** Interleave `4` to `8` independent 8x8 FP32 accumulator tiles per
     simdgroup (for example `2x2` or `4x2` output subtiles) with 2-stage operand double
     buffering (`A0/B0`, `A1/B1`), keeping per-thread register occupancy high on both `G17G`
     and `G18G` without spilling to device memory.

## 4. Mapping to Metal 4 NAX and Vulkan Cooperative Matrix

### Metal 4 NAX (`zig/kernels/metal/`)
- Prefer XOR-swizzled threadgroup staging so 8x8
  fragment loads avoid threadgroup bank conflicts while feeding both A and B operand banks.
- Structure outer loops as `for k_tile` -> `for m_subtile` -> `for n_subtile` so consecutive
  `matmul2d` / `simdgroup_multiply_accumulate` ops always rotate across independent C tiles
  before revisiting `C[0][0]`, naturally separating wait slots on both `G17G` and `G18G`.
- Keep K-tile accumulation order strictly fixed (no split-K atomic reductions) so `G17G` and
  `G18G` produce deterministic repeat bytes on every run.

### Vulkan (`VK_KHR_cooperative_matrix` / Mesa Borealis)
- When targeting AGX3 hardware through Vulkan compute drivers, declare explicit FP32
  `coopmat` accumulators and avoid assuming zero-cycle accumulator forwarding between
  adjacent `coopMatMulAdd` instructions on the same accumulator variable.
- Keep subgroup/workgroup shared staging within `<= 30 KiB` per workgroup so occupancy allows
  at least two resident workgroups per GPU core to hide wait-slot latency when register banks
  are constrained.
- Gate every Vulkan cooperative-matrix kernel behind the standard 5-gate kernel contract and
  never rely on driver-specific undocumented wait-slot ordering.

## 5. Kernel Qualification Checklist for `G17G` / `G18G`

Before promoting any AGX3 matrix kernel from experimental to default:
- [ ] Accumulators are FP32 (`f32matmad8x8` / FP32 `coopmat`); Gate 4 integer sums pass.
- [ ] At least 4 independent 8x8 accumulator tiles are interleaved between dependent K-steps.
- [ ] Zero register spills confirmed in compiled Metal AIR / Vulkan shader statistics.
- [ ] Gate 1 (NaN/Inf), Gate 2 (5-run repeat & non-alias), Gate 3 (tile edges vs FP64), and
      Gate 5 (device limits + planted red controls) all pass on target silicon.
