# Build-Time Policy for Long-Tail Non-GEMM MSL-to-SPIR-V Kernels

This document defines TensorFold's build-time (ahead-of-time) policy for compiling long-tail
non-GEMM Metal Shading Language (MSL) compute kernels into validated Vulkan SPIR-V binaries.

## 1. Scope and Hard Boundary

TensorFold maintains two distinct kernel classes on Vulkan:

1. **Hand-authored Vulkan GLSL/SPIR-V (mandatory for hot paths):**
   - All quantized matrix multiplications (`qmm*.comp`, `fused_gate_up_swiglu_q4.comp`),
     attention kernels (`sdpa_online_decode.comp`, `sdpa_*`), recurrent state scans
     (`gated_delta_*.comp`), and greedy reduction passes MUST stay hand-authored in
     `zig/kernels/vulkan/`.
   - Automated MSL-to-SPIR-V translation of tiled GEMMs typically drops throughput to roughly
     `0.3x` of native Vulkan schedules and risks altering accumulation order across threads.
     Translated GEMMs are never admitted.
2. **Long-tail non-GEMM ops (eligible for build-time MSL-to-SPIR-V):**
   - Elementwise activations, bespoke normalization variants, position-embedding helpers,
     auxiliary tensor layouts, and family-specific routing or gating glue during Day-0 model
     bring-up.
   - Any long-tail kernel that becomes a measured serving bottleneck (> 2% of step wall time)
     must be replaced by a hand-tuned Vulkan compute shader.

## 2. Ahead-of-Time Build Pipeline

Long-tail translation runs strictly at build time during developer qualification or CI asset
generation. The pipeline stages are:

1. **Frontend lowering (`clang -x cl -cl-std=clc++2021`):**
   - Compile clean-room TensorFold `.metal` compute sources against a minimal, clean-room
     `metal_stdlib` header shim that maps `device`/`constant`/`threadgroup` address spaces,
     vector types, and explicit IEEE-754 helpers (`as_type`, `bf16` RNE conversions, NaN-safe
     max) to OpenCL C++2021.
   - Emit typed LLVM IR at `-O0`, followed by controlled inlining and SROA only.
   - **Never run `InstCombine` or fast-math reassociation passes** before SPIR-V lowering:
     aggressive algebraic reassociation breaks FP32 summation order, drops NaN propagation,
     and strips typed pointer metadata required by SPIR-V lowering.
2. **SPIR-V emission (`clspv`):**
   - Lower typed LLVM IR to Vulkan 1.2/1.3 SPIR-V (`--spv-version=1.5` for broad driver
     compatibility without mandatory `maintenance4` `LocalSizeId`).
   - Disable relaxed precision (`RelaxedPrecision`) and unsafe contraction; enforce explicit
     FP32 accumulation and exact storage-buffer ABI alignment matching `zig/src/vulkan/params.zig`.
3. **Static verification (`spirv-val` + ABI check):**
   - Every emitted `.spv` image must pass `spirv-val --target-env vulkan1.2` (or `vulkan1.3`)
     with zero warnings or errors.
   - Verify static entry-point workgroup size (`LocalSize`), descriptor set 0 storage-buffer
     binding count (`<= 10`), push-constant byte length, and shared-memory byte budget.

## 3. Zero Runtime Toolchain Invariant

- Shipped `tensorfold-native` and standalone Vulkan binaries embed **ONLY** pre-validated,
  4-byte-aligned `.spv` binary assets as compile-time embedded byte slices.
- **Zero Python, LLVM, Clang, libclang, or `clspv` runtime dependencies** may ever be linked,
  invoked, or bundled at runtime.
- Builds that do not opt into build-time asset regeneration consume pre-validated SPIR-V images
  or hand-authored GLSL shaders with zero external compiler dependencies.

## 4. Exactness and Kernel Contract Admission

Before any build-time translated `.spv` kernel can move from experimental to served paths, it
must pass TensorFold's five-gate kernel contract (`zig/src/core/contract/`):

1. **Gate 1 (Non-finite class parity):** Exact `NaN`, `+Inf`, and `-Inf` output class parity
   against the independent FP64 host reference.
2. **Gate 2 (Repeatability and non-aliasing):** Five consecutive dispatches produce bit-identical
   output bytes, leave read-only inputs unmodified, preserve guard bands, and honor aliasing rules.
3. **Gate 3 (Shape edges and FP64 oracle):** Matches the FP64 reference within the declared
   accumulator error bound (or matches an unfused baseline bit-for-bit when replacing a fusion)
   across minimum, tile-minus-step, tile, tile-plus-step, and maximum served shapes.
4. **Gate 4 (FP32 accumulation):** Integer stress tests confirm no hidden FP16 accumulation.
5. **Gate 5 (Device resource limits):** Shared memory, workgroup dimensions, and push-constant
   bytes fit declared Vulkan device limits, and every planted defect control fails red.

## 5. Clean-Room Provenance Rule

- Only original, clean-room TensorFold `.metal` sources authored inside this repository may be
  processed through the build-time MSL-to-SPIR-V pipeline.
- Never feed third-party or rival-engine shader code into the compiler pipeline; verify every
  commit with `tools/copy_scan.py` and `tools/pr_check.py`.
