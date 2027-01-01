# Qwen4 CUDA UTQ Mixed-Rate Dispatch & Dense Batch Reuse

Verified on `rtx-pro-6000-blackwell-maxq` (`linux/x86_64`, `sm_120`, `nvcc 13.2.86`) against `swbiggart/Qwen4-35B-A3B-UTQ-3.92bpw-16G@e05050f1d124a7907b26663fcfa82a7b43cf4ef1`.

- **Date:** 2026-12-31
- **Grade:** served_exactness, served_speed, kernel_contract
- **Base:** `8634e22adc05196f866678063f48ef1508fc70d5`
- **Head:** `36a9810b225a1d33f5222d0627d9a0e7870533dd`
- **5-SM `nvcc 13.2.86` cubin compile (`sm_80, 86, 89, 120, 121`):** 141/141 UTQ kernels compile with 0 warnings/errors, 0 B stack frame, and 0 spill stores/loads across all 705 entries (unchanged CUDA kernel sources from `c563996ad9c8`).
- **Live SM120 contract (`tf-cuda-test kernel-contract utq`):** 21/21 kernels pass gates 1-4 (including `utq_mixed_lookup_64` across 10 shapes, `utq_batch_b2_w4` across 2 shapes, `utq_batch_b4_w4` across 7 shapes, and `utq_batch_b8_w8` across 8 shapes, all worst `0.000` of bound); 21/21 planted controls red; 0 limit problems (`gates 5558 ms, limits 654 ms`).
- **Exactness (`tf-receipt-v1`):** `0499868194dd9fd5a8af1f310382d2b62c27864a70d4edbe596d1efbce2bc809` (4/4 non-skipped prompts `token_equal: true` in both receipts; `logprobs_long` skipped as unsupported; `control.diverged: true`).

| Receipt | Workload | Order | Base tok/s | Head tok/s | Gain | Base Noise |
|---|---|---|---:|---:|---:|---:|
| `perf-receipt.json` (`2611da1a58157218`) | Single-stream (`C=1`) | `base,head,head,base` | 179.457 | 218.656 | **+21.84%** | 0.63% |
| `perf-receipt-c8.json` (`0d4da99f10475929`) | Concurrent (`--parallel 8 --context 8192`, `--concurrency 8`, 4 active prompts) | `base,head,head,base` | 279.833 | 306.659 | **+9.59%** | 0.07% |
