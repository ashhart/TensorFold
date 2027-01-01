# A DFlash2 drafter for Nemotron on CUDA

Grades: `served_speed`, `served_exactness`. Date: 2027-01-01. Source commit: `f937ca656839d3a274518abebb6842e48cf1c1cf`, on main at `49aa17ad0beac8985202e7ad7f765c51dc2d22c8`.

Two GB10s (sm_121, 128 GB), every comparison on one of them, CUDA 13.3, Zig 0.17.0. Target `third-intelligence/edama-petit-0.1-31b-a3b-nvfp4` at `0a91ae15d656f534bf12a52a15778ec50d080691`, a 31B mixture without an MTP head. Drafter `Bizuayeu/edama-petit-0.1-31b-a3b-DFlash2-BF16` at `b5c464bbb15d1e209d973f97a063acd3f9618de7`.

## With `--drafter`

`perf-receipt.json`: `tools/perf_receipt.py run --draft --check-draft --pairs 2`, one stream, `main` with its default drafts against this commit with `--drafter`, each server alone on the machine, started for its round and stopped after it. Both ran with `--context 20480 --parallel 1`. The tool gives `--serve-arg` to both servers and `main` refuses this drafter, so a wrapper, `perf_alone.py`, adds `--drafter` to this head's servers alone; starting, stopping, rounds and hashes are the tool's own. 49.55 to 182.80 tok/s, +268.90 %, `main` against itself 0.43 %. Tokens are equal on every prompt. Most of that is one prompt: "List the integers from 1 to 3600" has 16,384 of the 16,832 tokens and runs at 3.84x. The others run at 1.17x (`prose_greedy`), 1.09x (`code_greedy`), 1.68x (`reasoning_greedy`), 1.25x (`prose_seeded`). These ratios are of each arm's last round.

| `--context 8192 --parallel 8 --prompt-cache-gib 0` | `--no-drafts` | copies only, as by default | `--drafter` | against no drafts | against copies only |
| --- | --- | --- | --- | --- | --- |
| 16 prompts one at a time, to their ends or 1,024 tokens, greedy | 52.1 s | 52.5 s | 41.4 s | 1.258x | 1.268x |
| 120 more requests one at a time, 60 prompts with thinking off and on, at most 512 tokens, greedy | 748.8 s | 730.8 s | 485.8 s | 1.541x | 1.504x |
| 32 creative prompts one at a time, up to 64 tokens, greedy | 33.4 s | 33.4 s | 32.4 s | 1.032x | 1.032x |
| the same 32, sampled at 1 | 33.4 s | 33.4 s | 33.6 s | 0.995x | 0.995x |
| 2 streams at once, 256 tokens each, greedy | 92.8 tok/s | 92.2 tok/s | 96.6 tok/s | 1.041x | 1.047x |
| 4 streams at once, 256 tokens each, greedy | 136.8 tok/s | 133.8 tok/s | 137.1 tok/s | 1.002x | 1.024x |
| 8 streams at once, 256 tokens each, greedy | 190.0 tok/s | 187.6 tok/s | 190.3 tok/s | 1.002x | 1.014x |
| 1 stream, four of the 16 prompts, 256 tokens, sampled at 1 | 59.3 tok/s | 59.9 tok/s | 83.2 tok/s | 1.402x | 1.388x |
| 8 streams at once, 256 tokens each, sampled at 1 | 189.4 tok/s | 186.8 tok/s | 190.6 tok/s | 1.006x | 1.020x |

Means over 2 servers an arm on one GB10, which took turns in both orders. The three arms are one binary. Seconds are decode time, from a reply's first token to its last, summed over the prompts. Tokens a second are all streams together, or the mean of the replies' own rates at one stream. The 16 prompts are `tools/bench_prompts.json`; at 2 to 8 streams each group of prompts starts at another of them. One stream sampled at 1 covers four of them.

| Greedy, alone, to its end or 1,024 tokens | tokens | `--no-drafts` | copies only | `--drafter` | against no drafts | against copies only |
| --- | --- | --- | --- | --- | --- | --- |
| `sum-1-250` | 6 | 0.07 s | 0.07 s | 0.08 s | 0.85x | 0.86x |
| `bash-line-count` | 23 | 0.35 s | 0.35 s | 0.38 s | 0.93x | 0.93x |
| `multiply-17-23` | 61 | 0.99 s | 1.02 s | 1.03 s | 0.96x | 1.00x |
| `linear-equation` | 72 | 1.17 s | 1.27 s | 0.74 s | 1.57x | 1.71x |
| `blue-sky` | 77 | 1.25 s | 1.25 s | 1.19 s | 1.05x | 1.06x |
| `sql-left-join` | 80 | 1.30 s | 1.32 s | 1.21 s | 1.07x | 1.09x |
| `heist-story` | 115 | 1.89 s | 1.89 s | 1.93 s | 0.98x | 0.98x |
| `rectangle` | 139 | 2.29 s | 2.35 s | 1.16 s | 1.98x | 2.02x |
| `rust-reverse-words` | 145 | 2.39 s | 2.45 s | 1.89 s | 1.26x | 1.29x |
| `fishing-village` | 147 | 2.42 s | 2.43 s | 1.97 s | 1.23x | 1.23x |
| `dinner-idea` | 151 | 2.49 s | 2.49 s | 2.54 s | 0.98x | 0.98x |
| `sleep-tips` | 155 | 2.56 s | 2.56 s | 1.85 s | 1.38x | 1.38x |
| `prime-221` | 160 | 2.64 s | 2.75 s | 1.61 s | 1.64x | 1.71x |
| `c-primes-raw` | 384 | 6.41 s | 6.37 s | 4.13 s | 1.55x | 1.54x |
| `quicksort-raw` | 397 | 6.62 s | 6.40 s | 3.95 s | 1.68x | 1.62x |
| `js-debounce-raw` (cut) | 1,024 | 17.26 s | 17.54 s | 15.78 s | 1.09x | 1.11x |

Drafts pay on the whole, not on every prompt: 5 of the 16 prompts, 5 of the 120 requests and 16 (greedy) and 24 (sampled) of the 32 creative texts run under 0.985x of no drafts. `speed.json` has each of them. The next cells were picked to hurt a drafter, or to show where copies alone do well. Each workload has eight prompts and a cell at N streams runs the first N, so one stream is a single prompt:

| `--context 8192 --parallel 8 --prompt-cache-gib 0` | `--no-drafts` | copies only, as by default | `--drafter` | against no drafts | against copies only |
| --- | --- | --- | --- | --- | --- |
| creative writing, 64 tokens; 1 stream; greedy | 59.7 tok/s | 59.8 tok/s | 58.2 tok/s | 0.975x | 0.973x |
| creative writing, 64 tokens; 1 stream; sampled at 0.8 | 59.7 tok/s | 59.7 tok/s | 57.2 tok/s | 0.959x | 0.960x |
| creative writing, 64 tokens; 2 streams; greedy | 91.0 tok/s | 91.2 tok/s | 88.5 tok/s | 0.972x | 0.970x |
| creative writing, 64 tokens; 2 streams; sampled at 0.8 | 90.7 tok/s | 89.8 tok/s | 85.7 tok/s | 0.945x | 0.955x |
| creative writing, 64 tokens; 4 streams; greedy | 133.2 tok/s | 133.3 tok/s | 131.8 tok/s | 0.989x | 0.988x |
| creative writing, 64 tokens; 4 streams; sampled at 0.8 | 132.6 tok/s | 131.9 tok/s | 132.8 tok/s | 1.002x | 1.007x |
| creative writing, 64 tokens; 8 streams; greedy | 179.9 tok/s | 179.4 tok/s | 177.1 tok/s | 0.985x | 0.987x |
| creative writing, 64 tokens; 8 streams; sampled at 0.8 | 180.5 tok/s | 178.4 tok/s | 177.6 tok/s | 0.984x | 0.995x |
| a text asked back, 320 tokens; 1 stream; greedy | 58.8 tok/s | 336.1 tok/s | 335.7 tok/s | 5.705x | 0.999x |
| a text asked back, 320 tokens; 1 stream; sampled at 0.8 | 58.6 tok/s | 334.6 tok/s | 344.0 tok/s | 5.868x | 1.028x |
| a text asked back, 320 tokens; 4 streams; greedy | 143.1 tok/s | 236.2 tok/s | 216.2 tok/s | 1.511x | 0.915x |
| a text asked back, 320 tokens; 4 streams; sampled at 0.8 | 143.2 tok/s | 348.9 tok/s | 325.9 tok/s | 2.275x | 0.934x |
| a text asked back, 320 tokens; 8 streams; greedy | 209.8 tok/s | 287.9 tok/s | 247.4 tok/s | 1.179x | 0.859x |
| a text asked back, 320 tokens; 8 streams; sampled at 0.8 | 210.4 tok/s | 293.9 tok/s | 276.4 tok/s | 1.314x | 0.941x |

| Cold prompt, one stream, seconds to the first token | `main` | this head, no `--drafter` | this head, `--drafter` | with it, against without |
| --- | --- | --- | --- | --- |
| 2,048 tokens | 0.317 | 0.317 | 0.321 | +1.2% |
| 8,192 tokens | 1.155 | 1.152 | 1.163 | +0.9% |
| 32,768 tokens | 5.298 | 5.298 | 5.301 | +0.1% |

## Without `--drafter`

On the other GB10, as the cold prompts and `exactness.txt`.

| No `--drafter`, tok/s | `main` | this head | |
| --- | --- | --- | --- |
| 1 stream, sampled at 1 | 60.3, 60.2 | 60.4, 60.3 | +0.1% |
| 8 streams, sampled at 1 | 187.9, 188.1 | 188.0, 187.4 | -0.2% |
| 1 stream, greedy | 63.9, 63.9 | 64.0, 63.8 | +0.0% |
| 2 streams, greedy | 92.8, 92.6 | 92.9, 92.6 | +0.1% |
| 4 streams, greedy | 134.4, 134.6 | 134.9, 134.2 | +0.1% |
| 8 streams, greedy | 188.5, 188.7 | 188.8, 188.2 | -0.1% |

Two or more values are launches, in launch order.

## Exactness

3,260 replies of 280 requests stand behind these tables. Each request has one token list over every arm, launch and stream count. `exactness.txt` holds the replies compared with `"draft": false`, greedy and seeded, one at a time and 2, 4 and 8 at once, and `tensorfold-native verify`.

## Again

```sh
python3 docs/receipts/nemotron-dflash2/perf_alone.py DRAFTER run --base-bin MAIN --head-bin HEAD --model TARGET --served-model NAME --serve-arg=--name --serve-arg=NAME --serve-arg=--context --serve-arg=20480 --serve-arg=--parallel --serve-arg=1 --draft --check-draft --pairs 2 --out perf-receipt.json
tensorfold-native serve TARGET --context 8192 --parallel 8 --prompt-cache-gib 0 [--no-drafts | --drafter DRAFTER]
python3 tools/bench_concurrent.py URL MODEL --levels 2,4,8 --temperatures 0 --tokens 256 --reps 1 --prompts PROMPTS
python3 tools/bench_concurrent.py URL MODEL --levels 1,8 --temperatures 1 --tokens 256 --reps 1 --prompts PROMPTS
tensorfold-native serve TARGET --context 40960 --parallel 1 --prompt-cache-gib 0 [--drafter DRAFTER]
python3 tools/bench_cache.py URL MODEL --tokens 8 --repeats 1 --streams 1 --prompt-file IDS --expected-prompt-tokens N --require-cold
```

- PROMPTS is `tools/bench_prompts.json`, rotated: every second rotation at 2, 4 and 8 streams, every fourth one at temperature 1. `bench_concurrent.py` holds replies to `--tokens`; the replies that end by themselves came one at a time from the same requests with `ignore_eos` off.
- The 120 requests are the last four prompts of each of five kinds in three samples of nvidia/Nemotron-Post-Training-Dataset-v2, each with thinking off and on: 60 prompts. None is in the drafter's training text.
- The 32 creative prompts are ours, half Japanese and half English, thinking off; `speed.json` names them.
- IDS is a JSON list of N ids, three a length: `r = random.Random(N + k); [r.randrange(1000, 60000) for _ in range(N)]` for k = 0, 1, 2.
