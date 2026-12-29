# Nanbeige4.3-3B with its DFlash2 drafter on CUDA

Grades: `served_speed`, `served_exactness`. Date: 2026-12-30. Source commit: `3adf4d240ee241e7611e25bc38db8e9cc4517816`, against main
`4f75d896429cedaa22b8b21ff66f2b501879b245` without `--drafter` (main does not start with this drafter).

One GB10, CUDA 13.3, Zig 0.17.0. `Nanbeige/Nanbeige4.3-3B` at `2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12` (BF16) with
`Nanbeige/Nanbeige4.3-3B-Dflash2` at `0cf2149218bd5ea806c0e7c0760b146b036bd2c4` in BF16 (now `--drafter-bits 0`), `--context 8192 --parallel 1 --prompt-cache-gib 0`.

[perf-receipt.json](perf-receipt.json), from `tools/perf_receipt.py run --draft --check-draft --pairs 2`: one stream, both servers up, the
arms in the order base, head, head, base, twice.

| | tok/s |
|---|---|
| main, no `--drafter` | 19.975 |
| this commit, `--drafter` | 37.270 (+86.58 %) |
| base against base | 0.34 % |

Every prompt gives the same tokens in both arms. The log-probability prompt is skipped on both: this family does not serve them.
The six receipts taken for this change between 2026-12-23 and 2026-12-30, on three GB10s, hold the same token hashes
(`exactness_sha256` `f9d2b883dcfc80cd`).
