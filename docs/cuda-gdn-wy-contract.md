# CUDA chunked-WY TF32 GDN contract

The ordinary CUDA contract registers live `fn_gdn_wy_prep`, `fn_gdn_wy_recur`, and `ops.wy` pipeline cases plus four planted red controls on `sm_80+`.
`PrepCase` runs `fn_gdn_wy_prep` directly and checks all five outputs (`W`, `U`, `M`, `G`, `G_end`), tail-chunk zero padding, nonfinite propagation, repeatability, and FP32 dot accumulation.
`RecurCase` runs `fn_gdn_wy_recur` directly in separate-state and in-place modes and checks both readouts (`ys_out`) and all `32 x 128 x 128` recurrent-state elements (`state_out`) against exact FP64 `recurRef` within derived TF32 bounds.
`PipelineCase` runs the production `ops.wy` wrapper in separate-state and in-place modes across single-slab and multi-slab (`rows = 1025`) shapes and compares both readouts and recurrent-state elements against the live CUDA predecessor `fn_gdn_rows_to`.

Planted controls fail Gate 3 (`shapes`) as required:
- `control: CUDA fn_gdn_wy_prep swaps q and k`
- `control: CUDA fn_gdn_wy_recur swaps W and U`
- `control: CUDA fn_gdn_wy pipeline swaps q and k`
- `control: CUDA fn_gdn_wy pipeline drops tail row`

Gate 4 (`sums`) uses TF32-exact integer witnesses (`65536`, `1`, `66048`, `385`) so `cvt.rna.tf32.f32` is lossless while FP16 overflows and BF16 drops accumulation precision.

Host checks, without CUDA images or devices:

```sh
zig build test-flashnext-gdn-wy-host test-flashnext-gdn-wy-contract-host
zig build test-gradient-serving test-environment-host check-native-cuda-host
```

Device contract and resource checks on `sm_80+` with the matching CUDA compiler:

```sh
zig build fatbins kernel-contract-fatbins install-cuda-contract-runner -Dnvcc="$NVCC" -Dsm=120
zig-out/bin/tf-cuda-test kernel-contract fn_gdn_wy
zig-out/bin/tf-cuda-test kernel-contract-limits zig-out/fatbin
zig-out/bin/tf-cuda-test kernel-contract
```

The resource records (`zig/src/core/contract/gdn_wy_records.zig`) declare real launch identities (`fn_gdn_wy_prep`: 256 threads, 0 dynamic bytes, `min_sm = 80`; `fn_gdn_wy_recur`: 64 threads, 0 dynamic bytes, `min_sm = 80`) and keep per-compiler usage pending until raw local compiler receipts exist.
An author-reported register count does not qualify Gate 5.

## Nondefault precision and model-fidelity gate

`TF_FLASHNEXT_GDN_WY` is strictly opt-in (`0` or `1`, default `0`, blank refused at startup before device or checkpoint open).
When unset or `0`, the module and scratch slab are not loaded and `main`'s prefill path is unchanged.
Because `TF_FLASHNEXT_GDN_WY=1` uses TF32 `mma.sync.aligned.m16n8k8` operand rounding (10 explicit mantissa bits) on chunk GEMMs, it is a documented nondefault approximate mode.
Before promotion or default-on consideration, require:
1. Default-off (`unset` and `0`) bit-identical outputs against `main` on identical checkpoints, prompts, and settings.
2. Live device contract passes (`fn_gdn_wy` gates 1-4 plus Gate 5 raw compiler receipts) on each target SM.
3. Model-level fidelity qualification for `TF_FLASHNEXT_GDN_WY=1` against exact defaults (logprob/KL/eval parity, multi-turn resume/state carryover, and solo-vs-concurrent consistency).
4. Isolated `tools/perf_receipt.py` A/B speed and peak-memory receipts bound to the final head.
