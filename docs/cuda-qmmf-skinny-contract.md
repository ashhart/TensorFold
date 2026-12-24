# CUDA skinny BF16 GEMV and fused shared SwiGLU contract

The normal CUDA contract registers `qmmf_skinny_sm120` BF16/F32 warp-GEMV (`GemvCase`, non-cluster split-K reduce on `sm_80+` and DSMEM cluster reduction on `sm_90+`) and fused shared-expert SwiGLU (`SwigluCase`, non-cluster reduce and cluster) plus four planted red controls.
Each positive case verifies exact FP64 reference parity, Gate 4 FP32 accumulation precision (exact cancellation witness), repeatability, and live predecessor parity against baseline `qmmf.Lane` (`lane.skinny = null`).

Planted controls fail Gate 3 (`shapes`) as required:
- `control: CUDA qmmf_skinny bf16 scale 1.5x`
- `control: CUDA qmmf_skinny f32 scale 1.5x`
- `control: CUDA qmmf_skinny drops last row`
- `control: CUDA qmmf_shared_swiglu swaps gate and up`

Host checks, without CUDA images or devices:

```sh
zig build test-qmmf-skinny-contract-host test-gradient-serving test-environment-host
```

Device contract and resource checks on `sm_80+` / `sm_120`:

```sh
zig build fatbins kernel-contract-fatbins install-cuda-contract-runner -Dnvcc="$NVCC" -Dsm=120
zig-out/bin/tf-cuda-test qmmf-skinny-contract
zig-out/bin/tf-cuda-test kernel-contract-limits zig-out/fatbin
zig-out/bin/tf-cuda-test kernel-contract
```

The resource records (`zig/src/core/contract/qmmf_skinny_records.zig`) declare all 27 launch identities (`threads = 128` for GEMV/SwiGLU, `256` for reduces; `dynamic = 0`; `min_sm = 80` non-cluster and `min_sm = 90`, `cluster = 8` for cluster variants) and keep per-compiler usage pending until raw local compiler receipts exist.

## Opt-in reduction-order change and qualification gate

Both `TF_QMMF_SKINNY_NA128` and `TF_FLASHNEXT_SHARED_FUSE` are strictly opt-in (`0` or `1`, default `0`, blank and invalid text refused before device access).
When unset or `0`, `qmmf.Lane` does not load `qmmf_skinny_sm120` and preserves existing `Lane` / `matmulMany` / separate shared-expert dispatch and `partBytes` calculations.
Explicitly pinned weights (`w.sk != 0`) bypass skinny dispatch even when enabled.
Because enabled execution reaches `sm_80+` and changes K-reduction order relative to predecessor `qmmf.Lane`, qualification before promotion requires:
1. Default-off (`unset` and `0`) bit-identical outputs against `main`.
2. Live device contract passes (`qmmf-skinny-contract` gates 1-4 plus Gate 5 raw compiler receipts) across target SMs.
3. Measured per-arm quality and isolated `tools/perf_receipt.py` speed/peak-memory receipts bound to the final head (`TF_QMMF_SKINNY_NA128=1`, `TF_FLASHNEXT_SHARED_FUSE=1`, and combined).
