# Nemotron's DFlash2 drafter in NVFP4 on CUDA

Grades: `served_speed`, `served_exactness`. Date: 2027-01-01. Source commit: `2c7fb5917e32b8cd6660dad77d31c3f09ca91e29`, on main at `8fb0d814a08715ee0292dd10048590499a3ce4bb`, which keeps the drafter in BF16.

One GB10 (sm_121, 128 GB), CUDA 13.3, Zig 0.17.0. Target `third-intelligence/edama-petit-0.1-31b-a3b-nvfp4` at `0a91ae15d656f534bf12a52a15778ec50d080691`, a 31B mixture without an MTP head. Drafter `Bizuayeu/edama-petit-0.1-31b-a3b-DFlash2-BF16` at `b5c464bbb15d1e209d973f97a063acd3f9618de7`.

`perf-receipt.json`: `tools/perf_receipt.py run --draft --check-draft --pairs 2`, one stream, `main` against this commit, both with `--drafter --context 20480 --parallel 1`, each server alone on the machine, started for its round and stopped after it. 186.14 to 208.85 tok/s, +12.20 %, `main` against itself 0.33 %. Tokens are equal on every prompt. By prompt, in each arm's last round: 1.15x (`prose_greedy`, 128 tokens), 1.19x (`code_greedy`, 128 tokens), 1.14x (`reasoning_greedy`, 128 tokens), 1.09x (`prose_seeded`, 64 tokens), 1.12x (`logprobs_long`, 16,384 tokens).

| `--context 8192 --parallel 8 --prompt-cache-gib 0` | `--no-drafts` | `--drafter-bits 0`, as `main` | NVFP4, the default | against BF16 | against no drafts |
| --- | --- | --- | --- | --- | --- |
| 16 prompts one at a time, to their ends or 1,024 tokens, greedy | 52.2 s | 41.2 s | 35.5 s | 1.160x | 1.470x |
| 60 requests one at a time, at most 512 tokens, greedy, thinking off | 304.0 s | 198.6 s | 175.6 s | 1.131x | 1.731x |
| the same 60, thinking on | 444.0 s | 285.4 s | 252.6 s | 1.130x | 1.757x |
| 32 creative prompts one at a time, up to 64 tokens, greedy | 33.4 s | 32.4 s | 30.0 s | 1.078x | 1.112x |
| the same 32, sampled at 1 | 33.4 s | 33.4 s | 31.2 s | 1.069x | 1.071x |
| 2 streams at once, 256 tokens each, greedy | 93.1 tok/s | 97.7 tok/s | 106.9 tok/s | 1.094x | 1.148x |
| 4 streams at once, 256 tokens each, greedy | 137.3 tok/s | 137.0 tok/s | 139.1 tok/s | 1.015x | 1.013x |
| 8 streams at once, 256 tokens each, greedy | 190.9 tok/s | 190.4 tok/s | 191.7 tok/s | 1.007x | 1.004x |
| 1 stream, four of the 16 prompts, 256 tokens, sampled at 1 | 59.5 tok/s | 83.2 tok/s | 93.4 tok/s | 1.123x | 1.571x |
| 8 streams at once, 256 tokens each, sampled at 1 | 190.5 tok/s | 191.0 tok/s | 191.6 tok/s | 1.003x | 1.006x |

Means over 3 servers an arm, which took turns in both orders, and 2 without drafts from the same day and host. The BF16 arm is `9798011de3`, the commit before this branch's last source commit, with `--drafter-bits 0`: the drafter and the rule for shared rounds are `main`'s. The servers without drafts ran that commit too. The NVFP4 arm, and `--drafter-bits 0` below, ran `2bfcccc7c0`, the last source commit before an amend that changed comments and tests alone. `perf-receipt.json`, `exactness.txt` and the cold prompts ran `2c7fb5917e` itself. Seconds are decode time, from a reply's first token to its last, summed over the prompts. Tokens a second are all streams together, or the mean of the replies' own rates at one stream. The 16 prompts are `tools/bench_prompts.json`; at 2 to 8 streams each group of prompts starts at another of them.

Under 0.985x of BF16, request by request: 0 of the 16 (natural), 2 of the 60 (thinking off), 0 of the 60 (thinking on), 1 of the 32 (creative greedy), 0 of the 32 (creative sampled at 1). The slowest is 0.92x, 102 tokens. `speed.json` has each of them. The next cells were picked to hurt a drafter, or to show where copies of the context do well. Each workload has eight prompts and a cell at N streams runs the first N, so one stream is a single prompt:

| `--context 8192 --parallel 8 --prompt-cache-gib 0` | `--no-drafts` | `--drafter-bits 0`, as `main` | NVFP4, the default | against BF16 | against no drafts |
| --- | --- | --- | --- | --- | --- |
| creative writing, 64 tokens; 1 stream; greedy | 59.9 tok/s | 58.3 tok/s | 58.9 tok/s | 1.011x | 0.984x |
| creative writing, 64 tokens; 1 stream; sampled at 0.8 | 59.8 tok/s | 57.3 tok/s | 58.3 tok/s | 1.016x | 0.975x |
| creative writing, 64 tokens; 2 streams; greedy | 91.3 tok/s | 88.5 tok/s | 87.8 tok/s | 0.992x | 0.961x |
| creative writing, 64 tokens; 2 streams; sampled at 0.8 | 91.0 tok/s | 85.8 tok/s | 86.4 tok/s | 1.007x | 0.949x |
| creative writing, 64 tokens; 3 streams; greedy | 114.7 tok/s | 113.0 tok/s | 112.3 tok/s | 0.994x | 0.979x |
| creative writing, 64 tokens; 3 streams; sampled at 0.8 | 113.8 tok/s | 111.1 tok/s | 111.0 tok/s | 0.999x | 0.976x |
| creative writing, 64 tokens; 4 streams; greedy | 133.7 tok/s | 132.2 tok/s | 133.0 tok/s | 1.006x | 0.995x |
| creative writing, 64 tokens; 4 streams; sampled at 0.8 | 133.1 tok/s | 133.3 tok/s | 131.8 tok/s | 0.989x | 0.991x |
| creative writing, 64 tokens; 5 streams; greedy | 147.9 tok/s | 144.1 tok/s | 147.5 tok/s | 1.023x | 0.997x |
| creative writing, 64 tokens; 5 streams; sampled at 0.8 | 147.5 tok/s | 145.1 tok/s | 147.1 tok/s | 1.014x | 0.998x |
| creative writing, 64 tokens; 6 streams; greedy | 161.9 tok/s | 158.1 tok/s | 160.1 tok/s | 1.013x | 0.989x |
| creative writing, 64 tokens; 6 streams; sampled at 0.8 | 161.6 tok/s | 159.1 tok/s | 161.2 tok/s | 1.013x | 0.997x |
| creative writing, 64 tokens; 7 streams; greedy | 172.0 tok/s | 169.1 tok/s | 170.5 tok/s | 1.008x | 0.991x |
| creative writing, 64 tokens; 7 streams; sampled at 0.8 | 172.1 tok/s | 169.4 tok/s | 170.9 tok/s | 1.008x | 0.993x |
| creative writing, 64 tokens; 8 streams; greedy | 180.9 tok/s | 177.2 tok/s | 179.2 tok/s | 1.011x | 0.990x |
| creative writing, 64 tokens; 8 streams; sampled at 0.8 | 181.1 tok/s | 178.0 tok/s | 180.0 tok/s | 1.011x | 0.993x |
| a text asked back, 320 tokens; 1 stream; greedy | 59.0 tok/s | 336.4 tok/s | 341.7 tok/s | 1.016x | 5.795x |
| a text asked back, 320 tokens; 1 stream; sampled at 0.8 | 58.7 tok/s | 344.4 tok/s | 348.5 tok/s | 1.012x | 5.934x |
| a text asked back, 320 tokens; 4 streams; greedy | 143.6 tok/s | 216.8 tok/s | 233.9 tok/s | 1.079x | 1.629x |
| a text asked back, 320 tokens; 4 streams; sampled at 0.8 | 143.8 tok/s | 328.8 tok/s | 335.1 tok/s | 1.019x | 2.331x |
| a text asked back, 320 tokens; 8 streams; greedy | 210.7 tok/s | 246.8 tok/s | 250.4 tok/s | 1.015x | 1.188x |
| a text asked back, 320 tokens; 8 streams; sampled at 0.8 | 211.2 tok/s | 276.0 tok/s | 280.3 tok/s | 1.016x | 1.327x |

That last source commit prices a shared round's drafts by the streams they leave waiting, so it also reaches a drafter kept in BF16. `--drafter-bits 0` with it against `--drafter-bits 0` without it, four servers each: 0.997x to 1.028x over 27 cells of 1 to 8 streams (`tok_s_bf16_drafter` in `speed.json`; its one-stream cell sampled at 1 is one prompt, the table's four).

A drafter reads every prompt row, so its matrices weigh on cold prompts too. Two servers a side, three random prompts of each size:

| Cold prompt, one stream, seconds to the first token | `main`, `--drafter` | this commit, `--drafter` | |
| --- | --- | --- | --- |
| 2,048 tokens | 0.321 | 0.320 | -0.1% |
| 8,192 tokens | 1.176 | 1.177 | +0.1% |
| 32,768 tokens | 5.297 | 5.303 | +0.1% |

## Exactness

4,456 replies of 280 requests stand behind these tables. A request is a prompt with its length, temperature and seed, and each has one token list over every arm, launch and stream count. `exactness.txt` holds the replies compared with `"draft": false`, greedy and seeded, one at a time and 2, 4 and 8 at once, and `tensorfold-native verify`.

## Again

```sh
python3 tools/perf_receipt.py run --base-bin MAIN --head-bin HEAD --model TARGET --served-model NAME --serve-arg=--name --serve-arg=NAME --serve-arg=--context --serve-arg=20480 --serve-arg=--parallel --serve-arg=1 --serve-arg=--drafter --serve-arg=DRAFTER --draft --check-draft --pairs 2 --chip gb10 --checkpoint-id REPO@REVISION --claim TEXT --base-sha BASE --head-sha COMMIT --out perf-receipt.json
tensorfold-native serve TARGET --context 8192 --parallel 8 --prompt-cache-gib 0 [--no-drafts | --drafter DRAFTER [--drafter-bits 0]]
python3 tools/bench_concurrent.py URL MODEL --levels 2,4,8 --temperatures 0 --tokens 256 --reps 1 --prompts PROMPTS
python3 tools/bench_concurrent.py URL MODEL --levels 1,8 --temperatures 1 --tokens 256 --reps 1 --prompts PROMPTS
python3 tools/bench_cache.py URL MODEL --tokens 8 --repeats 1 --streams 1 --prompt-file IDS --expected-prompt-tokens N --require-cold
```

PROMPTS, the 60 requests and the 32 creative prompts are those of `../nemotron-dflash2/README.md`. The cold prompts ran with `--context 40960 --parallel 8 --prompt-cache-gib 0`, and IDS is a list of N random token ids.
