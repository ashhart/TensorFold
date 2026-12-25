# Nanbeige4.3-3B with its DFlash2 drafter on CUDA

Grades: `served_speed`, `served_exactness`. Date: 2026-12-25. Source commit: `d1711abada9aaf92eb147ddb48b793dcc574d6f3`, against main
`295d2272fb7dd397832da7b1c8ac645e5692395a` without `--drafter` (main does not start with this drafter).

One GB10, CUDA 13.3, Zig 0.17.0. `Nanbeige/Nanbeige4.3-3B` at `2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12` (BF16) with
`Nanbeige/Nanbeige4.3-3B-Dflash2` at `0cf2149218bd5ea806c0e7c0760b146b036bd2c4`, `--context 8192 --parallel 1 --prompt-cache-gib 0`.

[perf-receipt.json](perf-receipt.json), from `tools/perf_receipt.py run --draft --check-draft --pairs 2`: one stream, both servers up, the
arms in the order base, head, head, base, twice.

| | tok/s |
|---|---|
| main, no `--drafter` | 19.553 |
| this commit, `--drafter` | 36.145 (+84.86 %) |
| base against base | 0.12 % |

Every prompt gives the same tokens in both arms. The log-probability prompt is skipped on both: this family does not serve them.
