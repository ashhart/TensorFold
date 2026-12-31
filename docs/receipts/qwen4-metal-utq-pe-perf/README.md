# Qwen4 Metal UTQ Per-Expert Specialization & Small-Group Padding Skip

Verified on `apple-m5-ultra` (`darwin/arm64`) under `TF_METAL4=1` against `swbiggart/Qwen4-35B-A3B-UTQ-3.92bpw-16G@e05050f1d124a7907b26663fcfa82a7b43cf4ef1`.

- **Date:** 2026-12-31
- **Grade:** served_exactness, speed
- **Base:** `746b3c9ccc509ee67ead2f93157187aa79324c84`
- **Head:** `333693d55a858b8a321f013af8417500a79cbfa3`
- **Metal shader check:** `zig build check-utq-metal-shaders` (Metal 3.1, 3.2, 4.0 `-Wall -Wextra -Werror`) PASS.
- **Live GPU contract suite:** `zig build test-utq-metal-store-gpu` PASS (covers `metal_utq_store_gpu.zig`, `metal_utq_kernels_gpu.zig`, and `metal_utq_pe_perf_gpu.zig`).
- **Offline Gate 5 (M1/M2):** 23/23 UTQ pipelines pass declared thread counts (including `utq_moe_gate_up_pe_rows`, `utq_moe_down_pe_rows`, `utq_moe_gate_up_pe_wide`, `utq_moe_down_pe_wide` at 512/512/128/128 threads); 7/7 kernels pass gates 1-4; 3/3 planted controls red; 0 limit problems (`gates 47 ms, limits 2645 ms`).
- **Exactness (`tf-receipt-v1`):** `3545d1127468a87004dec68fc709fdde36d78cd6cc91c2ddc9ef0b9361bb050f` (4/4 non-skipped prompts `token_equal: true` in both receipts; `logprobs_long` skipped as unsupported; `control.diverged: true`).

| Receipt | Workload | Order | Base tok/s | Head tok/s | Gain | Base Noise |
|---|---|---|---:|---:|---:|---:|
| `perf-receipt.json` (`a47a4a4ef6a38c61`) | Single-stream (`C=1`) | `base,head,head,base` | 106.748 | 110.575 | **+3.59%** | 1.85% |
| `perf-receipt-c8.json` (`7cf44048a7b511dd`) | Concurrent (`--concurrency 8`, 4 active prompts) | `base,head,head,base` | 63.560 | 64.480 | **+1.45%** | 0.24% |
