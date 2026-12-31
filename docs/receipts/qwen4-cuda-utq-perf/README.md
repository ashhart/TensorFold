# Qwen4 CUDA UTQ Mixed-Rate Dispatch & Dense Batch Reuse

Verified on `rtx-pro-6000-blackwell-maxq` (`linux/x86_64`, `sm_120`, `nvcc 13.2.86`) against `swbiggart/Qwen4-35B-A3B-UTQ-3.92bpw-16G@e05050f1d124a7907b26663fcfa82a7b43cf4ef1`.

- **Date:** 2026-12-31
- **Grade:** served_exactness, served_speed, kernel_contract
- **Base:** `8634e22adc05196f866678063f48ef1508fc70d5`
- **Head:** `0fc327fd61926a7d0ce8254e61d49d7079481b03`
- **5-SM `nvcc 13.2.86` cubin compile (`sm_80, 86, 89, 120, 121`):** 141/141 UTQ kernels compile with 0 warnings/errors, 0 B stack frame, and 0 spill stores/loads across all 705 entries (unchanged CUDA kernel sources from `c563996ad9c8`).
- **Live SM120 contract (`tf-cuda-test kernel-contract utq`):** 21/21 kernels pass gates 1-4 (including `utq_mixed_lookup_64` across 10 shapes, `utq_batch_b2_w4` across 2 shapes, `utq_batch_b4_w4` across 7 shapes, and `utq_batch_b8_w8` across 8 shapes, all worst `0.000` of bound); 21/21 planted controls red; 0 limit problems (`gates 5558 ms, limits 654 ms`).
- **Exactness (`tf-receipt-v1`):** `0499868194dd9fd5a8af1f310382d2b62c27864a70d4edbe596d1efbce2bc809` (4/4 non-skipped prompts `token_equal: true` in both receipts; `logprobs_long` skipped as unsupported; `control.diverged: true`).

| Receipt | Workload | Order | Base tok/s | Head tok/s | Gain | Base Noise |
|---|---|---|---:|---:|---:|---:|
| `perf-receipt.json` (`85a62e59ff79ff83`) | Single-stream (`C=1`) | `base,head,head,base` | 184.525 | 224.090 | **+21.44%** | 0.02% |
| `perf-receipt-c8.json` (`f5bdc8a68f69ed67`) | Concurrent (`--concurrency 8`, 4 active prompts) | `base,head,head,base` | 255.248 | 290.742 | **+13.91%** | 0.01% |
