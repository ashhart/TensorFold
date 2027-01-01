# Near a reply's end, a block only once a draft has landed

Grades: `served_speed`, `served_exactness`. Date: 2026-12-31. Source commit: `d4878bcf5284ee1a08d650f4dd73851239abfb72`, on main at `38d757ab09fe3e9982e3594f156d7b1513f43e73`.

One GB10 (sm_121, 128 GB), CUDA 13.3, Zig 0.17.0. `Nanbeige/Nanbeige4.3-3B` at `2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12` (BF16) with `Nanbeige/Nanbeige4.3-3B-Dflash2` at `0cf2149218bd5ea806c0e7c0760b146b036bd2c4`, `--context 8192 --parallel 8 --prompt-cache-gib 0`, `tools/bench_concurrent.py`, a fresh server an arm, the arms in both orders. Every server ran with `TF_SHARED_PRICE_LOG=1`.

| 64-token creative writing, aggregate tok/s, one GB10, greedy / sampled | no `--drafter` | `main` | this branch | `main` against no `--drafter` | this branch against no `--drafter` |
|---|---|---|---|---|---|
| 4 streams | 63.2 / 62.9 | 73.2 / 65.6 | 73.0 / 65.7 | 1.16x / 1.04x | 1.16x / 1.04x |
| 6 streams | 91.2 / 90.4 | 90.3 / 87.0 | 90.6 / 90.0 | 0.990x / 0.962x | 0.993x / 0.995x |
| 8 streams | 116.6 / 115.5 | 115.9 / 114.8 | 115.8 / 114.8 | 0.994x / 0.993x | 0.993x / 0.994x |

| Mixed prompts, 384 tokens, aggregate tok/s | servers a side | `main` | this branch | |
|---|---|---|---|---|
| 3 streams, greedy | 12 | 106.7 (104.6 to 108.6) | 106.3 (103.4 to 108.2) | 0.996x |
| 3 streams, sampled | 12 | 123.0 (122.0 to 123.9) | 122.8 (121.9 to 123.8) | 0.998x |
| 4 streams, greedy | 12 | 98.0 (96.2 to 99.7) | 97.7 (94.8 to 99.2) | 0.997x |
| 4 streams, sampled | 12 | 95.5 (94.0 to 97.0) | 95.3 (93.7 to 96.6) | 0.997x |

In brackets: the slowest and the fastest server. The first four servers a side gave 1.009x, 1.000x, 1.010x and 0.990x, from top to bottom. We then added eight a side and read all twelve. The standard error of a ratio is 0.2 to 0.5 %.

Against no `--drafter`, over 100 cells at 1, 2, 4, 5, 6, 7 and 8 streams: the slowest is 0.9868x (a text asked back, 320 tokens; 8 streams; temperature 0). 3,240 replies were compared, and each request has one token list in every arm that ran it. Eight streams whose replies end one by one: 1.11x at temperature 0 and 1.11x at temperature 0.8, by another measure, tokens over the time to the last one; 128 replies, no difference.

`standard-pack.json`: `tools/perf_receipt.py run --draft --check-draft --pairs 2` at `--parallel 1`, main and this commit, both with `--drafter`: 37.04 to 37.11 tok/s, +0.19 %, base against base 1.44 %. Tokens are equal on every prompt it scores (the log-probability prompt is skipped on both: this family does not serve them), and `verify --allow-no-speedup` passes. The tool's prompts run one stream, and this change acts only where streams share rounds, so this file shows that one stream keeps its speed. The change itself shows in the first table.

`speed.json` holds every server's cells.
