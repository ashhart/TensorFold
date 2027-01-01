# CUDA SM count and launch-geometry audit

This document summarizes the static CUDA physical-SM and launch-geometry audit tracked in issue
`#4951` and enforced by [cuda_sm_geometry_audit.py](../tools/zig/cuda_sm_geometry_audit.py). Live
NVCC 13.3 SM120 resource receipts and multi-device profiler validation remain tracked in `#4951`.

## 1. Dynamic `multiprocessor_count` sizing

Runtime CUDA modules query the live device's `.multiprocessor_count` attribute rather than
assuming a fixed GPU size. Across `zig/src/`, over 35 runtime CUDA files query
`multiprocessor_count` dynamically, including all Qwen4-35B-A3B CUDA entry points:

- [cuda_safetensors_experts.zig](../zig/src/families/qwen4/cuda_safetensors_experts.zig)
- [cuda_prompt.zig](../zig/src/families/qwen4/cuda_prompt.zig)
- [cuda_fitq_weights.zig](../zig/src/families/qwen4/cuda_fitq_weights.zig)

## 2. Explicit physical-SM allowlist

Cards that share a compute capability can differ sharply in physical SM count (for example,
SM120 RTX 5090 Mobile has 82 SMs while SM120 RTX 5090 Desktop has 170 SMs; SM121 DGX Spark GB10
has 48 SMs; SM110 Jetson Thor has 20 SMs). Every literal physical-SM comparison (`==`, `!=`, `>=`,
`<=`, `>`, `<` with SM >= 8) in runtime Zig source must be allowlisted in
[cuda_sm_geometry_audit.py](../tools/zig/cuda_sm_geometry_audit.py):

| Source file | Guarded SM count | Card class and scope |
|---|---|---|
| [affine4_kernels.zig](../zig/src/cuda/affine4_kernels.zig#L82) | `82` | SM120 RTX 5090 Mobile `mlp128` override path |
| [kernels.zig](../zig/src/cuda/kernels.zig#L256) | `>= 96` | SM120 wide-SM concurrent-stream kernel threshold |
| [nvfp4.zig](../zig/src/cuda/nvfp4.zig#L137-L177) | `82` | SM120 RTX 5090 Mobile `prompt16` small-M gate (excludes 170-SM desktop) |
| [nvfp4_thor.zig](../zig/src/cuda/nvfp4_thor.zig#L25-L27) | `20` | SM110 Jetson Thor NVFP4 prefill capacity gate |
| [qmmf.zig](../zig/src/cuda/qmmf.zig#L130) | `>= 96` | SM120 wide-SM `half_below` / `quarter_below` tile thresholds (`#L130`, `#L271`) |
| [qmmf_bulk.zig](../zig/src/families/ernie5_5/qmmf_bulk.zig#L24) | `48` | SM121 DGX Spark GB10 bulk QMMF path guard |
| [cuda_mt2.zig](../zig/src/families/qwen3_5/cuda_mt2.zig#L26-L29) | `170` | SM120 RTX 5090 Desktop MT2 2-16-row decode window |
| [cuda_prompt_coop.zig](../zig/src/families/qwen3_5/cuda_prompt_coop.zig#L30-L87) | `170` | SM120 RTX 5090 Desktop cooperative FP8 prompt attention |

Note: legacy `zig/src/cuda/w4a8.zig` (`170` SMs) is tracked in `OPTIONAL_LEGACY_SM_GATES` so its
removal under the Zero-Lossy Pledge does not trip stale-allowlist failures.

Running `python3 tools/zig/cuda_sm_geometry_audit.py --check` fails immediately if any new
unallowlisted fixed-SM comparison is added to runtime CUDA code, or if an active permanent
allowlist entry goes stale.

## 3. Pending compiler-receipt gate on `main`

In [registry.zig](../zig/src/core/contract/registry.zig#L63), `prompt16 FP8 small-row`
(`prompt_smallm_symbol`) remains marked `.later_pending = true` until a live NVCC 13.3 SM120
compiler receipt replaces the 13.0 entry. Host tests and `cuda_sm_geometry_audit.py` surface this
explicitly so no compiler resource record is silently assumed across toolchains.

## 4. Running the audit

```bash
python3 tools/zig/cuda_sm_geometry_audit.py --check
python3 -m unittest tools/test_cuda_sm_geometry_audit.py
```
