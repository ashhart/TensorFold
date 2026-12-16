# CDNA3 gfx942 HIP foundation

gfx942 uses BF16 activations on native wave64. Its hardware capability row still refuses the RDNA BF16 dot2 instruction and WMMA11/12. The portable BF16 pair widens both elements exactly and performs FP32 FMA on the low pair with the accumulator, then the high pair with that result. Attention and affine/dense tiles share that primitive. It has two ordered FP32 rounding nodes, no intermediate BF16/FP16 sum, and IEEE nonfinite propagation. This is a GPU implementation; it does not dispatch inference to the CPU. No MFMA tile or throughput claim is added.

The build macro `TF_DOT2_BF16` selects BF16 storage aliases; the independent `TF_DEVICE_BF16_DOT2` guard selects the native RDNA instruction. On gfx942 only the former is enabled. Flash Next TFQ6/NVFP4 therefore passes its existing BF16 storage admission check. This capability does not qualify a checkpoint or remove other format, shape, resource or feature refusals.

The exact base target is `gfx942`. Runtime identities can include validated `sramecc+/-` and `xnack+/-` features. A generic image is accepted on the same base; an explicit compiled feature requirement must match the device. Unknown, malformed, repeated, incompatible and neighboring targets refuse rather than substitute.

All compiler entry points select native64 for gfx942 and native32 for the existing RDNA targets. Logical32 routing, reduction, scratch and row ownership remain unchanged. The subwave mask selects the calling half only on a native64 wave. The prefill dot body is forced inline. ISA fallbacks retain the existing shuffle widths and fold order.

The dedicated tuning table uses target-only crossover seeds from the supplied MI300X affine sweep: kp3 for plain prompts up to 8 rows, then kp1 through 128 plain rows and portable GEMM beyond. Routed kp3 takes at most 1,024 items and four pairs per item; kp1 takes at most six pairs per item, then GEMM. These routed bounds use the actual plan fields; prompt row bounds do not constrain routed entries. A grid over the qualified steady timing cells chooses those item/density bounds by geometric relative loss. Block remains the fallback when GEMM policy is off. Costs are ordinal ranks, not microseconds.

The supplied 3,962-line log contains 3,206 TUNE records over 727 cells, including 122 unqualified records and 9 with more than 3% noise. Its source head and activation dtype are absent. The supplied FP16 prerequisite suggests an FP16 run; these seeds require fresh BF16 timing and exactness receipts before any BF16 speed claim. Shape-specific winners vary, so the compact table does not claim to reproduce every measured winner. Mandatory BF16 selection coverage exercises stream and GEMM policies independently and rejects an empty table or missing fallback. Every existing RDNA tuning document and capability row is unchanged.

Resource receipts are separate from capability admission. The four RDNA tables remain byte-for-byte unchanged. The separate gfx942 table preserves 859 real AMDGPU ELF measurement rows from HIP 7.17.26434 / AMD clang 24.0.0git at revision bdc35841c97ff51400273b91d7bc05c96e19c2d9. All 448 existing launch symbols resolve: 439 have native wave64 resource declarations, and nine WMMA entry points retain explicit unserved trap bodies because gfx942 has no WMMA. The compiler profile records VGPR allocation high-water marks, including the accumulator region; all 143 AGPR-using rows have VGPR minus AGPR equal to 256. The resource model checks the supplied 512-register total, 64 KiB LDS, 1024-thread architecture cap and each kernel’s compiler workgroup bound without adding AGPRs to that high-water mark again. It is a frozen compiler-resource profile, not a general occupancy estimator. GPU builds and all-target object exports verify the actual compiler version; live/object audits compare raw VGPR, SGPR, AGPR, LDS, scratch, wavefront and workgroup metadata. A new compiler or symbol needs fresh measurements rather than an N/A success.

## Host checks

```sh
zigb -Dhip=true -Dhip-arch=gfx942 hip-host-test check-native-hip-host -Dfixed-cpu --test-timeout 5m
zigb test-hip-headers test-environment-host test-gradient-serving -Dfixed-cpu --test-timeout 5m
python3 tools/zig/env_names.py --check
python3 tools/zig/forced_path_switches.py --check
```

The host tests instrument the actual production subwave helper header at native32 and native64, including logical groups at threads32/96, paired masks, group ownership and planted legacy faults. They also cover strict target matching, independent wave observations, portable selection, finite-reference NaN refusal and192-GiB discrete admission with mock transfers above2^32. The production pair also runs on the host against independent FP64 replay at both FP32 nodes, with controls for swapped pair order and a narrowed intermediate, BF16-only range, cancellation, NaN and infinity. Host execution does not establish AMD instruction lowering or real GPU byte equality.

## Device qualification

On a provisioned gfx942 ROCm system, using its installed HIP compiler and the normal device reservation:

```sh
zigb -Dhip=true -Dhip-arch=gfx942 -Dhipcc=HIPCC hip-gpu-test hip-affine-test hip-kernel-test hip-affine-tune
zigb -Dhip=true -Dhip-arch=gfx942 -Dhipcc=HIPCC hip-kernel-contract-objects
zigb -Dhip=true -Dhip-arch=gfx942 -Dhipcc=HIPCC native-hip
```

Record exact source, compiler flags, target feature requirements, driver attributes and code-object wave/resource metadata. Require native64 agreement for probe, driver and every reached object. Confirm the forced-inline prefill body has no out-of-line dot call or the associated private-memory spill.

For numerical qualification retain independent exact bytes, poisoned outputs, guards and intended-failure controls. Cover paired distinct GEMM rows and Inkling queries, disjoint routing winners, top-k ties, a finite TFQ6 group adjacent to a NaN group, partial native waves, tails and both logical halves. Require native32 regression receipts too. Kernel suite PASS counts must distinguish executed cases from unavailable WMMA skips. An F16 fixture must never upload BF16 patterns as F16 by inference.

The measured resource profile is host-auditable; physical driver/code-object agreement and numerical device gates still need a gfx942 run. Qualify the actual supported checkpoint/format against its approved serial baseline for plain/drafted, fresh/resumed and solo/concurrent logits, state and token bytes before paired timing. Host tests or a scalar smoke test do not establish checkpoint-wide exactness or speed.
