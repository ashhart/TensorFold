# Nanbeige4.3-3B with its DFlash2 drafter on CUDA

Grades: `served_speed`, `served_exactness`. Date: 2026-12-23. Source commit: `47f31ad02c9827269542f31da4d5add75aa9ece4`, against main
`5a54d745a3fb0d7838aa3b314b17a6fdcb9e393d` without `--drafter` (main does not start with this drafter).

One GB10, CUDA 13.3, Zig 0.17.0. `Nanbeige/Nanbeige4.3-3B` at `2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12` (BF16) with
`Nanbeige/Nanbeige4.3-3B-Dflash2` at `0cf2149218bd5ea806c0e7c0760b146b036bd2c4`, `--context 8192 --parallel 1 --prompt-cache-gib 0`.

[perf-receipt.json](perf-receipt.json), from `tools/perf_receipt.py run --draft --check-draft --pairs 2`: one stream, both servers up, the
arms in the order base, head, head, base, twice.

| | tok/s |
|---|---|
| main, no `--drafter` | 19.938 |
| this commit, `--drafter` | 36.819 (+84.67 %) |
| base against base | 0.04 % |

Every prompt gives the same tokens in both arms. The log-probability prompt is skipped on both: this family does not serve them.
