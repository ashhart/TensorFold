# Nanbeige4.3-3B with its DFlash2 drafter in NVFP4 on CUDA

Grades: `served_speed`, `served_exactness`. Date: 2026-12-31. Source commit: `84f894ba8c375ec1022b73ca712d1d2987be4275`, against `main` at
`4ef201bdd82f585a0741c0b991219fb1c1719cf5`, which keeps the drafter in BF16.

One GB10, CUDA 13.3, Zig 0.17.0. `Nanbeige/Nanbeige4.3-3B` at `2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12` (BF16) with
`Nanbeige/Nanbeige4.3-3B-Dflash2` at `0cf2149218bd5ea806c0e7c0760b146b036bd2c4`.

`perf-receipt.json`: `tools/perf_receipt.py run --draft --check-draft --pairs 2`, `--parallel 1`, one stream, both servers up, the
arms in the order base, head, head, base, twice: 36.83 to 40.11 tok/s, +8.9 %, `main` against itself 1.38 %. Every prompt that runs gives the same tokens in both arms.

`speed.json`: the cells below, one value a server. Two servers an arm, `--context 8192 --parallel 8 --prompt-cache-gib 0`, in the order no
`--drafter`, BF16, NVFP4, NVFP4, BF16, no `--drafter`, greedy and at temperature 0.8. A cell at N streams runs the first N prompts of its file, so one stream is one prompt.
The 64-token sets run each prompt twice. The 5- and 7-stream cells of creative writing at 256 tokens are in `speed.json` alone.
`--drafter-bits` is left at its default, 4 (NVFP4); 0 keeps BF16.
All 3,024 replies have one token list a request over the three arms.

| replies held to 384 tokens, `tools/bench_prompts.json`, aggregate tok/s, greedy / sampled | no `--drafter` | `main`, BF16 | this commit, NVFP4 | against no `--drafter` | against BF16 |
|---|---|---|---|---|---|
| 1 stream | 22.8 / 21.9 | 41.8 / 36.3 | 43.9 / 38.3 | 1.93x / 1.75x | 1.05x / 1.05x |
| 2 streams | 37.5 / 37.0 | 103.7 / 93.5 | 112.0 / 108.3 | 2.98x / 2.92x | 1.08x / 1.16x |
| 3 streams | 50.5 / 50.1 | 105.7 / 122.0 | 126.8 / 132.8 | 2.51x / 2.65x | 1.20x / 1.09x |
| 4 streams | 66.7 / 65.6 | 95.8 / 94.3 | 112.6 / 110.5 | 1.69x / 1.68x | 1.18x / 1.17x |
| 5 streams | 82.8 / 81.4 | 90.8 / 100.8 | 134.0 / 124.3 | 1.62x / 1.53x | 1.48x / 1.23x |
| 6 streams | 97.7 / 96.5 | 100.7 / 102.2 | 108.8 / 121.5 | 1.11x / 1.26x | 1.08x / 1.19x |
| 7 streams | 111.4 / 110.4 | 113.8 / 111.8 | 116.1 / 113.2 | 1.04x / 1.02x | 1.02x / 1.01x |
| 8 streams | 126.2 / 125.1 | 125.7 / 126.0 | 129.8 / 129.9 | 1.03x / 1.04x | 1.03x / 1.03x |

Against no `--drafter`, `main`'s BF16 drafter → this commit, greedy / sampled:

| | 1 stream | 2 streams | 4 streams | 6 streams | 8 streams |
|---|---|---|---|---|---|
| 64-token replies, the same prompts | 2.59x / 2.47x → 2.77x / 2.64x | 2.68x / 2.56x → 2.82x / 2.82x | 1.50x / 1.79x → 1.67x / 1.99x | 0.993x / 0.995x → 0.995x / 1.003x | 0.994x / 0.993x → 0.995x / 0.995x |
| creative writing, English and Japanese, 256 tokens | 1.15x / 1.13x → 1.25x / 1.20x | 1.05x / 1.06x → 1.20x / 1.11x | 1.02x / 1.02x → 1.06x / 1.06x | 0.993x / 0.999x → 0.994x / 1.01x | 0.991x / 0.999x → 0.992x / 0.999x |
| creative writing, 64 tokens | 1.35x / 1.39x → 1.41x / 1.49x | 1.18x / 1.23x → 1.31x / 1.30x | 1.13x / 1.04x → 1.20x / 1.20x | 0.995x / 0.967x → 0.999x / 0.965x | 0.994x / 0.996x → 0.991x / 0.995x |
| random characters on request, 64 tokens |  | 1.35x / 1.52x → 1.55x / 1.64x | 1.17x / 1.24x → 1.32x / 1.34x | 0.993x / 0.996x → 0.989x / 0.990x | 0.993x / 0.994x → 0.996x / 0.993x |
| prompts of about 3,700 tokens, 128-token replies |  | 1.38x / 1.30x → 1.46x / 1.43x | 1.01x / 1.01x → 1.03x / 1.04x | 0.998x / 1.005x → 0.992x / 1.01x | 1.01x / 1.000x → 1.003x / 0.991x |
| long prompts that end in a request for creative writing, 128 tokens |  | 1.10x / 1.05x → 1.19x / 1.09x | 1.000x / 0.988x → 0.990x / 1.02x | 1.01x / 1.01x → 1.005x / 1.003x | 0.999x / 0.987x → 0.999x / 0.986x |
| prompts that ask for a text back, 320 tokens | 1.33x / 1.37x → 1.38x / 1.43x |  | 1.10x / 1.12x → 1.11x / 1.15x | 0.998x / 1.000x → 1.003x / 1.01x | 0.988x / 0.993x → 0.995x / 0.994x |
