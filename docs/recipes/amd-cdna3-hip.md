# CDNA3 gfx942 HIP foundation

This is a provisional FP16 native-wave64 foundation. It does not qualify every checkpoint or the full HIP backend on gfx942. BF16 scalar-dot, WMMA11/12 and MFMA are unavailable. Existing family dtype/format refusals remain in force. A future BF16/MFMA implementation needs its own product and rounding contracts.

The exact base target is `gfx942`. Runtime identities can include validated `sramecc+/-` and `xnack+/-` features. A generic image is accepted on the same base; an explicit compiled feature requirement must match the device. Unknown, malformed, repeated, incompatible and neighboring targets refuse rather than substitute.

All compiler entry points select native64 for gfx942 and native32 for the existing RDNA targets. Logical32 routing, reduction, scratch and row ownership remain unchanged. The subwave mask selects the calling half only on a native64 wave. The prefill dot body is forced inline. ISA fallbacks retain the existing shuffle widths and fold order.

The dedicated tuning table contains portable ordinal preferences, not measured performance costs. Mandatory selection coverage rejects an empty table or missing fallback. It preserves default family and policy checks; it supplies no target timing or occupancy claim.

Resource receipts are separate from capability admission. The existing four RDNA measured tables remain unchanged. The default `hip-kernel-contract-limits` input contains only gfx1030, gfx1100, gfx1151 and gfx1201, so their full audits remain usable. Optional `hip-kernel-contract-objects` exports also include gfx942 bringup images. Explicitly auditing that directory, or a live unrecorded gfx942 target, refuses with `UnqualifiedArchitecture`; it cannot return a successful N/A. Add real target metadata and an independently validated CDNA allocation model before calling that audit qualified. Do not fill those rows with RDNA measurements or placeholder successes.

## Host checks

```sh
zigb -Dhip=true hip-host-test check-native-hip-host -Dfixed-cpu --test-timeout 5m
zigb test-hip-headers test-environment-host test-gradient-serving -Dfixed-cpu --test-timeout 5m
python3 tools/zig/env_names.py --check
```

The host tests instrument the actual production subwave helper header at native32 and native64, including logical groups at threads32/96, paired masks, group ownership and planted legacy faults. They also cover strict target matching, independent wave observations, portable selection, finite-reference NaN refusal and192-GiB discrete admission with mock transfers above2^32. Instrumented intrinsics do not establish AMD instruction lowering or real GPU byte equality.

## Device qualification

On a provisioned gfx942 ROCm system, using its installed HIP compiler and the normal device reservation:

```sh
zigb -Dhip=true -Dhip-arch=gfx942 -Dhipcc=HIPCC hip-gpu-test hip-affine-test hip-kernel-test
zigb -Dhip=true -Dhip-arch=gfx942 -Dhipcc=HIPCC hip-kernel-contract-objects
zigb -Dhip=true -Dhip-arch=gfx942 -Dhipcc=HIPCC native-hip
```

Record exact source, compiler flags, target feature requirements, driver attributes and code-object wave/resource metadata. Require native64 agreement for probe, driver and every reached object. Confirm the forced-inline prefill body has no out-of-line dot call or the associated private-memory spill.

For numerical qualification retain independent exact bytes, poisoned outputs, guards and intended-failure controls. Cover paired distinct GEMM rows and Inkling queries, disjoint routing winners, top-k ties, a finite TFQ6 group adjacent to a NaN group, partial native waves, tails and both logical halves. Require native32 regression receipts too. Kernel suite PASS counts must distinguish executed cases from unavailable WMMA skips. An F16 fixture must never upload BF16 patterns as F16 by inference.

Full kernel-contract resource gates remain incomplete until measured gfx942 records and the CDNA limit model exist. Keep that refusal. Then qualify the actual supported checkpoint/format against its approved serial baseline for plain/drafted, fresh/resumed and solo/concurrent logits, state and token bytes before paired timing. Host tests or a scalar smoke test do not establish checkpoint-wide exactness or speed.
