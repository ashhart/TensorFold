# A shared round's DFlash2 blocks in one pass, Nemotron on CUDA

Grades: `served_speed`, `served_exactness`. Date: 2027-01-02. Source commit: `c7076473afe0751fd7a56f23bc670b1866c96d98`, on `381a707ac2e08d3f1dd1a4da300139e55c09bb65`, which drafts one stream's block after another.

Two GB10s (sm_121, 128 GB), both sides of each comparison on the same one, CUDA 13.3, Zig 0.17.0. Target `third-intelligence/edama-petit-0.1-31b-a3b-nvfp4` at `0a91ae15d656f534bf12a52a15778ec50d080691`, a 31B mixture without an MTP head. Drafter `Bizuayeu/edama-petit-0.1-31b-a3b-DFlash2-BF16` at `b5c464bbb15d1e209d973f97a063acd3f9618de7`, in NVFP4 as by default. The servers of these tables ran with `--context 8192 --parallel 8 --prompt-cache-gib 0`, the cold prompts, the long ones and `verify` with `--context 40960`, and the standard pack with `--context 20480 --parallel 1`.

What a server times at its start, the mean of 8 servers a side. "In turn" is one stream's time as often as streams draft:

| Streams that draft | their blocks, in turn | one pass | their absorbs, in turn | one pass |
| --- | --- | --- | --- | --- |
| 2 | 5.16 ms | 2.72 ms | 0.36 ms | 0.20 ms |
| 4 | 10.32 ms | 3.30 ms | 0.73 ms | 0.22 ms |
| 8 | 20.65 ms | 4.89 ms | 1.46 ms | 0.35 ms |

Replies at once. 8 servers a side and two with `--no-drafts`, in an order fixed before the first number. A row is the mean of its servers, with the standard error of the ratio:

| tok/s, all streams together | in turn | one pass | one pass against in turn | against no drafts |
| --- | --- | --- | --- | --- |
| 256-token replies; 2 streams; greedy | 106.2 | 114.4 | 1.077x ± 0.010 | 1.240x |
| 256-token replies; 4 streams; greedy | 138.6 | 142.4 | 1.027x ± 0.003 | 1.044x |
| 256-token replies; 8 streams; greedy | 190.4 | 190.6 | 1.001x ± 0.001 | 1.005x |
| 256-token replies; 8 streams; sampled at 1 | 193.1 | 194.0 | 1.005x ± 0.002 | 1.020x |
| a text asked back, 320 tokens; 4 streams; greedy | 232.7 | 243.7 | 1.048x ± 0.004 | 1.707x |
| a text asked back, 320 tokens; 8 streams; greedy | 248.6 | 279.7 | 1.125x ± 0.007 | 1.335x |
| a text asked back, 320 tokens; 4 streams; sampled at 0.8 | 331.5 | 340.5 | 1.027x ± 0.006 | 2.382x |
| a text asked back, 320 tokens; 8 streams; sampled at 0.8 | 277.7 | 280.0 | 1.009x ± 0.005 | 1.333x |

The next rows were picked to hurt a drafter: short replies whose drafts are seldom kept. A cell at N streams runs the first N of eight prompts:

| tok/s, all streams together | in turn | one pass | one pass against in turn | against no drafts |
| --- | --- | --- | --- | --- |
| creative writing, 64 tokens; 2 streams; greedy | 86.9 | 88.2 | 1.014x ± 0.002 | 0.973x |
| creative writing, 64 tokens; 3 streams; greedy | 111.7 | 113.0 | 1.011x ± 0.002 | 0.993x |
| creative writing, 64 tokens; 4 streams; greedy | 132.1 | 131.7 | 0.997x ± 0.003 | 0.991x |
| creative writing, 64 tokens; 5 streams; greedy | 144.6 | 146.0 | 1.010x ± 0.003 | 0.992x |
| creative writing, 64 tokens; 6 streams; greedy | 159.6 | 158.9 | 0.996x ± 0.001 | 0.988x |
| creative writing, 64 tokens; 7 streams; greedy | 169.7 | 169.0 | 0.996x ± 0.001 | 0.989x |
| creative writing, 64 tokens; 8 streams; greedy | 178.5 | 177.7 | 0.995x ± 0.001 | 0.989x |
| creative writing, 64 tokens; 2 streams; sampled at 0.8 | 85.8 | 86.3 | 1.006x ± 0.002 | 0.955x |
| creative writing, 64 tokens; 3 streams; sampled at 0.8 | 110.2 | 110.7 | 1.004x ± 0.002 | 0.980x |
| creative writing, 64 tokens; 4 streams; sampled at 0.8 | 131.4 | 130.6 | 0.994x ± 0.001 | 0.988x |
| creative writing, 64 tokens; 5 streams; sampled at 0.8 | 146.4 | 146.3 | 0.999x ± 0.002 | 0.998x |
| creative writing, 64 tokens; 6 streams; sampled at 0.8 | 160.6 | 158.5 | 0.987x ± 0.001 | 0.987x |
| creative writing, 64 tokens; 7 streams; sampled at 0.8 | 170.2 | 169.5 | 0.996x ± 0.001 | 0.990x |
| creative writing, 64 tokens; 8 streams; sampled at 0.8 | 179.0 | 178.3 | 0.996x ± 0.001 | 0.991x |

The lowest row is not noise. At six streams sampled at 0.8 the server drafts more than before and the text rejects most of it: 374 of 996 drafts were kept over 96 replies, against 147 of 206 (`drafts`).

The same rows before this moved onto `main`, `aee98ff0ef` against `2c7fb5917e` on another GB10, sixteen servers a side: 0.993x to 1.096x (`tok_s_before`).

One stream shares no round, so these show that it keeps its speed:

| tok/s, all streams together | in turn | one pass | one pass against in turn | against no drafts |
| --- | --- | --- | --- | --- |
| 256-token replies; 1 stream; sampled at 1 | 106.4 | 106.2 | 0.998x ± 0.002 | 1.796x |
| creative writing, 64 tokens; 1 stream; greedy | 58.4 | 58.3 | 0.998x ± 0.001 | 0.980x |
| creative writing, 64 tokens; 1 stream; sampled at 0.8 | 57.7 | 57.8 | 1.002x ± 0.003 | 0.974x |
| a text asked back, 320 tokens; 1 stream; greedy | 340.2 | 340.1 | 1.000x ± 0.000 | 5.803x |
| a text asked back, 320 tokens; 1 stream; sampled at 0.8 | 346.8 | 347.0 | 1.000x ± 0.000 | 5.943x |

Whole replies, one at a time, from the same earlier pair of commits, four servers a side and one with `--no-drafts`:

| One reply at a time, seconds of decode | in turn | one pass | one pass against in turn | against no drafts |
| --- | --- | --- | --- | --- |
| 16 prompts to their ends or 1,024 tokens, greedy | 36.0 | 36.0 | 0.998x | 1.466x |
| 60 requests, at most 512 tokens, greedy, thinking off | 177.8 | 178.1 | 0.998x | 1.728x |
| the same 60, thinking on | 255.6 | 256.0 | 0.999x | 1.756x |
| 32 creative prompts, up to 64 tokens, greedy | 30.4 | 30.5 | 0.998x | 1.109x |
| the same 32, sampled at 1 | 31.6 | 31.7 | 0.999x | 1.068x |

Under 0.985x of the base, request by request: 1 of the 16 (natural), 1 of the 60 (thinking off), 0 of the 60 (thinking on), 0 of the 32 (creative greedy), 1 of the 32 (creative sampled at 1). The slowest is 0.98x, 64 tokens. `speed.json` has every server's numbers.

A drafter kept in BF16 still takes one stream's block a pass, as on the base (`--drafter-bits 0` on both sides, 8 servers each): 0.991x to 1.003x over 27 cells of 1 to 8 streams (`tok_s_bf16_drafter`).

`standard-pack.json`: `tools/perf_receipt.py run --draft --check-draft --pairs 2` at `--parallel 1`, the base and this commit, both with `--drafter`: 205.22 to 204.82 tok/s, -0.19%, the base against itself 0.37%. Tokens are equal on every prompt, and `verify --allow-no-speedup` passes. The tool runs one stream, so this file too shows what does not change.

Prompt processing also uses the absorb path changed here. Two servers a side with `--context 40960`, three random prompts of each size:

| A cold prompt alone, seconds to the first token | base | this commit | |
| --- | --- | --- | --- |
| 2,048 tokens | 0.323 | 0.321 | -0.5% |
| 8,192 tokens | 1.178 | 1.177 | 0.0% |
| 32,768 tokens | 5.315 | 5.306 | -0.2% |

## Exactness

23,072 replies of 280 requests stand behind these tables. A request is a prompt with its length, temperature and seed, and each has one token list over every arm, server and stream count. `exactness.txt` holds the replies compared with `"draft": false`, and `tensorfold-native verify`.

## Again

```sh
tensorfold-native serve TARGET --context 8192 --parallel 8 --prompt-cache-gib 0 [--no-drafts | --drafter DRAFTER [--drafter-bits 0]]
python3 tools/bench_concurrent.py URL MODEL --levels 2,4,8 --temperatures 0 --tokens 256 --reps 1 --prompts PROMPTS
python3 tools/bench_concurrent.py URL MODEL --levels 1,8 --temperatures 1 --tokens 256 --reps 1 --prompts PROMPTS
python3 tools/bench_concurrent.py URL MODEL --levels 1,4,8 --temperatures 0,0.8 --tokens 320 --reps 1 --prompts TEXTS
python3 tools/bench_concurrent.py URL MODEL --levels 1,2,3,4,5,6,7,8 --temperatures 0,0.8 --tokens 64 --reps 2 --prompts CREATIVE
python3 tools/perf_receipt.py run --base-bin BASE --head-bin HEAD --model TARGET --served-model NAME --serve-arg=--name --serve-arg=NAME --serve-arg=--context --serve-arg=20480 --serve-arg=--parallel --serve-arg=1 --serve-arg=--drafter --serve-arg=DRAFTER --draft --check-draft --pairs 2 --chip gb10 --checkpoint-id REPO@REVISION --claim TEXT --base-sha BASE --head-sha COMMIT --out standard-pack.json
python3 tools/bench_cache.py URL MODEL --tokens 8 --repeats 1 --streams 1 --prompt-file IDS --expected-prompt-tokens N --require-cold
```

PROMPTS is `tools/bench_prompts.json`, TEXTS is `texts.json` and CREATIVE is `creative.json`. A server of the tables of replies at once ran the first line four times, with PROMPTS rotated to start at prompt 0, 4, 8 and 12 of its 16, the second once, from prompt 0, the third three times and the fourth once. The 60 requests and the 32 creative prompts are those of `../nemotron-dflash2/README.md`. IDS is a list of N token ids: `r = random.Random(20270101)`, then three lists for each N of 512, 2,048, 8,192 and 32,768 in that order, `[r.randrange(1000, 60000) for _ in range(N)]`. Every one was served with 0 cached tokens.
