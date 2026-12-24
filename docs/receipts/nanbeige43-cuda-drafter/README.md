# Nanbeige4.3-3B with its DFlash2 drafter on CUDA

Grades: `served_speed`, `served_exactness`. Date: 2026-12-25. Source commit: `3525faed8630265b9b9fad3af22ac4be95b4ea47`, against main
`e2cc203db4d2ac04ba7a9ded6d12124b3d03be09` without `--drafter` (main does not start with this drafter).

One GB10, CUDA 13.3, Zig 0.17.0. `Nanbeige/Nanbeige4.3-3B` at `2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12` (BF16) with
`Nanbeige/Nanbeige4.3-3B-Dflash2` at `0cf2149218bd5ea806c0e7c0760b146b036bd2c4`, `--context 8192 --parallel 1 --prompt-cache-gib 0`.

[perf-receipt.json](perf-receipt.json), from `tools/perf_receipt.py run --draft --check-draft --pairs 2`: one stream, both servers up, the
arms in the order base, head, head, base, twice.

| | tok/s |
|---|---|
| main, no `--drafter` | 19.864 |
| this commit, `--drafter` | 36.567 (+84.08 %) |
| base against base | 0.32 % |

Every prompt gives the same tokens in both arms. The log-probability prompt is skipped on both: this family does not serve them.
