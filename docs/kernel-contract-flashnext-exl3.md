# Kernel contract: Flash Next EXL3

The [kernel contract](kernel-contract.md)'s entries for Flash Next's EXL3 path and the controls it moved,
as #1441 wrote them.

## The canonical expert reduction

Flash Next EXL3's canonical expert reduction starts in the one-rank slice: `fn_exl3_leaf_tree`,
`fn_exl3_leaf_partial` and `fn_exl3_leaf_finish` register in `contract_flashnext_exl3_canon.zig`. Leaves,
tree additions and transported partials are float64; only the root converts once to float32, round-to-nearest-even.
Outputs match the host tree bit for bit (NaN payloads aside), including float64's exceptional classes.
Controls flatten the tree, drop NaNs, write an input, use bf16 adds or narrow partials to float32; each must fail
its intended gate. Independent integer-product references check error and TP independence without a sampled-error
tolerance. Checkpoint BF16 state boundaries are unchanged.

## Moved controls

The three Liquid-family planted faults live in `contract_liquid_controls.cuh`, included by `contract_controls.cu`;
the NVCC depfile tracks that header. Their entry points, launches and fault arithmetic are unchanged.
The row-major prompt control supplies the production caller's `P256=false`, `IDS=false`, `PN=0` policy to the shared
row body; its neighbouring-dimension fault is unchanged.

## The EXL3 launch and `fn_exl3_split_f16`

Flash Next's EXL3 launch (`flashnext_exl3_pending.zig`) carries only an nvcc 13.4 receipt: it stays pending under
13.0 to 13.3 and takes its 13.4 usage from `cuda_134`, which `pending_132.lookup` serves for that release.
That launch, `fn_exl3_split_f16`, also runs gates 1 to 4 on the CUDA runner (`contract_flashnext_exl3.zig`): an fp16
row splits into bf16 hi = bf16(x) and lo = bf16(x - hi), every output's bits must equal float64's (NaN stays NaN; an
infinity gives hi = Inf and lo = NaN), and the device's hi + lo must equal x for every finite pattern. Its shapes
hold all 65,536 fp16 patterns and partial last blocks (n = 1,000 and 65,537). Three controls go red: one flushing NaN
and Inf to zero (gate 1), one launching whole blocks only (gate 3, at every tail) and one writing hi over its input
(gate 2). Gate 4 is N/A: it has no sums.
