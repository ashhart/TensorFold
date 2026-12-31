# Nemotron's Mamba and attention matrices from TFQ v6 shards on CUDA

Grades: `served_speed`, `served_exactness`. Date: 2026-12-31. Source commit: `c2249e21057a75b97c5434d6018c66eea7f74d41`, on main at `b4c1777e9fef616a3c6334780f6b105232875d4f`. We measured three commits, and their machine code is byte for byte the same (`.text`, sha256 `49ba643c604c24a6…`): `72afb83e4e72cad886dea17b2a24c1f42a163a36`, `d6feea5182833699813a87abc74ace7625dd6caa`, which moves an export and widens a device test, and the source commit, which changes the prompt cache's verified key and host tests. `standard-pack.json` and `verify` are from the source commit, 2 and 4 streams sampled and `gpu-tests.txt` from the second, and every other cell below from the first.

One GB10 (sm_121, 128 GB), CUDA 13.3, Zig 0.17.0. `third-intelligence/edama-petit-0.1-31b-a3b-nvfp4` at `0a91ae15d656f534bf12a52a15778ec50d080691`: 23 Mamba and 6 attention layers, whose matrices it stores in BF16.

## With the shards

| edama-petit 31B-A3B NVFP4, one GB10 | Matrices in BF16, as released (`main`) | In TFQ v6 (this head) | |
| --- | --- | --- | --- |
| Decode, one stream, `--no-drafts` | 59.6, 60.1 | 86.6, 86.3 | 1.45x |
| Decode, one stream, drafts copied from the context | 63.4, 63.6 | 88.7, 88.4 | 1.39x |
| 2 streams, all together | 91.9, 92.3 | 121.2, 120.4 | 1.31x |
| 4 streams, all together | 133.6, 134.0 | 159.7, 159.3 | 1.19x |
| 8 streams, all together | 187.4, 187.7 | 211.1, 210.9 | 1.13x |
| One stream, sampled at 1 | 59.8, 60.1 | 94.5, 94.1 | 1.57x |
| 2 streams, sampled at 1 | 91.1, 90.8 | 122.8, 122.7 | 1.35x |
| 4 streams, sampled at 1 | 135.3, 134.6 | 162.3, 161.8 | 1.20x |
| 8 streams, sampled at 1 | 186.7, 187.1 | 212.2, 212.6 | 1.14x |
| Prompt of 2,048 tokens, cold, tok/s | 6,433, 6,463 | 6,710, 6,745 | 1.04x |
| Prompt of 8,192 tokens, cold, tok/s | 7,103, 7,084 | 7,531, 7,544 | 1.06x |
| Prompt of 32,768 tokens, cold, tok/s | 6,203, 6,201 | 6,534, 6,540 | 1.05x |
| Prompt of 65,536 tokens, cold, tok/s | 5,189, 5,198 | 5,428, 5,431 | 1.05x |
| Eight prompts together, cold, 14,617 tokens in all, tok/s | 6,228, 6,185 | 6,567, 6,581 | 1.06x |
| Eight prompts together, cold, 58,947 tokens in all, tok/s | 6,900, 6,882 | 7,363, 7,375 | 1.07x |
| These matrices on the GPU | 1.93 GiB | 0.72 GiB | |
| KL from the released matrices' answers, a lower bound | 0 | 0.026 ± 0.003 | best token the same: 96.98 % |

Two values are two launches, in launch order; the servers took turns, `main` first and last. `speed.json` holds the launches' cells and the token hashes.

Sampled at 1, one stream is four replies a launch, and 33% of the drafts were kept on the shards against 13% on `main`. Copies pay on few of the 16 greedy prompts: with the same `--parallel 1` (`--context` 40,960 with drafts, 73,728 without), 14 of them decode slower with drafts than with `--no-drafts` on the shards, by 7.8% at most, and 7 on `main`, by 2.6% at most. We read it so: a round is shorter with the shards, and a draft that misses costs more of it.

1,320 replies of 48 requests, 16 greedy and 32 sampled. On each checkpoint a request has one token list over all we ran: greedy with drafts at 1, 2, 4 and 8 streams and without them at one, sampled at 8 streams and parts of the 32 at 1, 2 and 4 too, over every launch. FP8 ran without drafts at one stream only. Sampled without drafts was not run here. The eight long prompts got 8 tokens each: 288 replies, one token list a prompt on each checkpoint.

The answers differ between the two columns: they are two checkpoints.

| The same matrices, one stream, `--no-drafts` | BF16 | FP8 | TFQ v6 |
| --- | --- | --- | --- |
| Decode, tok/s | 59.6, 60.1 | 79.8, 80.0 | 86.6, 86.3 |
| Prompt of 2,048 tokens, cold, tok/s | 6,433, 6,463 | 7,387, 7,349 | 6,710, 6,745 |
| Prompt of 8,192 tokens, cold, tok/s | 7,103, 7,084 | 8,169, 8,191 | 7,531, 7,544 |
| Prompt of 32,768 tokens, cold, tok/s | 6,203, 6,201 | 6,999, 7,005 | 6,534, 6,540 |
| Prompt of 65,536 tokens, cold, tok/s | 5,189, 5,198 | 5,751, 5,751 | 5,428, 5,431 |
| KL from BF16's answers, a lower bound | 0 | 0.043 ± 0.007 | 0.026 ± 0.003 |

| Launches for 58 matrices of these shapes, random weights, ms | BF16 | FP8 | TFQ v6 |
| --- | --- | --- | --- |
| 1 row | 9.1 | 4.8 | 3.9 |
| 8 rows | 9.1 | 4.8 | 3.9 |
| 16 rows | 9.2 | 4.9 | 4.5 |
| 512 rows | 24.2 | 15.6 | 17.8 |
| 4,096 rows | 186.4 | 111.4 | 139.7 |

Each number is the median of one shape's launch times the layers that have it, summed over the four shapes.

## Without shards

| No shards, tok/s, in launch order | `main` | This head | This head against `main` |
| --- | --- | --- | --- |
| Decode, one stream, `--no-drafts` | 59.6, 60.1 | 60.0, 60.1 | +0.4% |
| Decode, one stream, drafts copied from the context | 63.4, 63.6 | 63.4, 63.5 | 0.0% |
| 2 streams, all together | 91.9, 92.3 | 92.2, 92.3 | +0.2% |
| 4 streams, all together | 133.6, 134.0 | 134.3, 134.1 | +0.3% |
| 8 streams, all together | 187.4, 187.7 | 188.1, 187.8 | +0.2% |
| One stream, sampled at 1 | 59.8, 60.1 | 59.8, 60.0 | -0.1% |
| 2 streams, sampled at 1 | 91.1, 90.8 | 91.1, 90.7 | -0.1% |
| 4 streams, sampled at 1 | 135.3, 134.6 | 135.1, 134.6 | -0.1% |
| 8 streams, sampled at 1 | 186.7, 187.1 | 187.1, 187.2 | +0.1% |
| Prompt of 2,048 tokens, cold, tok/s | 6,433, 6,463 | 6,470, 6,437 | +0.1% |
| Prompt of 8,192 tokens, cold, tok/s | 7,103, 7,084 | 7,111, 7,131 | +0.4% |
| Prompt of 32,768 tokens, cold, tok/s | 6,203, 6,201 | 6,209, 6,204 | +0.1% |
| Prompt of 65,536 tokens, cold, tok/s | 5,189, 5,198 | 5,195, 5,202 | +0.1% |
| Eight prompts together, cold, 14,617 tokens in all, tok/s | 6,228, 6,185 | 6,215, 6,184 | -0.1% |
| Eight prompts together, cold, 58,947 tokens in all, tok/s | 6,900, 6,882 | 6,887, 6,885 | -0.1% |

`standard-pack.json`: 50.26 to 49.94 tok/s, -0.63 %, `main` against itself 0.19 %. An earlier run of the same machine code gave 50.29 to 50.45 tok/s, +0.32 %, `main` against itself 0.02 %. We read the two as the spread between runs. Tokens are equal on every prompt, 5 in all, in both, and `verify --allow-no-speedup` passes.

## Files

- `speed.json`: every launch's cells, the seconds to a cold prompt's first token (no token of any came from a cache), the drafts asked for and kept, and the token hash of every request on each checkpoint.
- `standard-pack.json`: `tools/perf_receipt.py run --draft --check-draft --pairs 2`, the released folder on `main` and on this commit.
- `gpu-tests.txt`: the device tests at `d6feea518`, whose device code this commit does not touch, and the shards against the checkpoint's own matrices.
- `quality.txt`: the KL by kind of prompt, `tensorfold-native verify` with the shards, and the converter's own report.
- `cut_mixers.py`: cuts the matrices for TFQ's converter.
- `kl.py`: runs `tools/quality_receipt` for the two checkpoints and makes the table in `quality.txt`.

## Again

```sh
mkdir cut shards
python3 cut_mixers.py CHECKPOINT cut/model.safetensors
tfq6-convert-cuda --input cut/model.safetensors --output shards --bits 6.0 --quality exact --eq sinkhorn --a8
tf-cuda-test nemotron-tfq6 shards cut
# B: the released folder's files and the shard beside them; CHECKPOINT itself stays as released
mkdir B && cp -L CHECKPOINT/* B/ && cp shards/*.tffp6 B/
# every serve below ran on CHECKPOINT and on B
# the rows without drafts and the cold prompts
tensorfold-native serve CHECKPOINT --context 73728 --parallel 1 --prompt-cache-gib 0 --no-drafts
python3 tools/bench_concurrent.py URL MODEL --levels 1 --temperatures 0 --tokens 256 --reps 1 --prompts PROMPTS
python3 tools/bench_cache.py URL MODEL --tokens 8 --repeats 1 --streams 1 --prompt-file IDS --expected-prompt-tokens N --require-cold
# the rows with drafts
tensorfold-native serve CHECKPOINT --context 8192 --parallel 8 --prompt-cache-gib 0
python3 tools/bench_concurrent.py URL MODEL --levels 1,2,4,8 --temperatures 0 --tokens 256 --reps 1 --prompts PROMPTS
python3 tools/bench_concurrent.py URL MODEL --levels 1,2,4,8 --temperatures 1 --tokens 256 --reps 1 --prompts PROMPTS
# eight long prompts together
tensorfold-native serve CHECKPOINT --context 16384 --parallel 8 --prompt-cache-gib 0
python3 tools/bench_concurrent.py URL MODEL --levels 8 --temperatures 0 --tokens 8 --reps 3 --prompts LONG
# drafts against --no-drafts prompt by prompt, both at --parallel 1
tensorfold-native serve CHECKPOINT --context 40960 --parallel 1 --prompt-cache-gib 0
python3 tools/bench_concurrent.py URL MODEL --levels 1 --temperatures 0 --tokens 256 --reps 1 --prompts PROMPTS
# the KL, B and then F, the FP8 folder, each against CHECKPOINT; tfq6 and fp8 are new folders
A="--context 40960 --parallel 1 --no-drafts"
python3 kl.py run tools/quality_receipt run --out tfq6 --tokens 192 --paths prompt --bin "$(command -v tensorfold-native)" --ref-model CHECKPOINT --opt-model B --ref-args "$A" --opt-args "$A" --ref-switch context-40960 --opt-switch context-40960 --head COMMIT --device gb10-128g --ref-checkpoint released --opt-checkpoint tfq6
python3 kl.py run tools/quality_receipt run --out fp8 --tokens 192 --paths prompt --bin "$(command -v tensorfold-native)" --ref-model CHECKPOINT --opt-model F --ref-args "$A" --opt-args "$A" --ref-switch context-40960 --opt-switch context-40960 --head COMMIT --device gb10-128g --ref-checkpoint released --opt-checkpoint fp8
python3 kl.py table tfq6 fp8
```

- `tfq6-convert-cuda` is https://github.com/ashhart/TFQ at `c12ca747cd9fb97f54f9649bd7956900e4954c38`. Its shard has sha256 `758fcb43d09f5befe6d619b2e311aaf0d88eef2f7fd7854566a22785f91b43fd`; a second cut and conversion gave the same bytes.
- PROMPTS is `tools/bench_prompts.json`, rotated: 16 rotations at one stream, so that each prompt runs alone; every second one at 2, 4 and 8 streams; every fourth one at temperature 1.
- IDS is a JSON list of N ids, three a length: `r = random.Random(N + k); [r.randrange(1000, 60000) for _ in range(N)]` for k = 0, 1, 2. The speed is N over the seconds to the first token, and `speed.json` holds each.
- LONG is eight prompts, "List k words that appear below." and 1,500 or 6,100 words drawn from a list of twenty with a seed of their own. The speed is all their tokens over the seconds to the last stream's first token, and the servers took turns as M H S S H M.
- The FP8 folder is made here too: one scale a matrix (q, k and v share theirs), the largest weight at 448, e4m3's largest value, and the nearest value for the rest, ties to the even code; `weight` and `weight_scale` as ModelOpt stores them.
- The KL is over the 20 prompts of `tools/quality_receipt`'s own pack that force a reply (code, JSON, mathematics, prose, other languages, tool calls), 192 tokens each: the released checkpoint's greedy answers scored by both, through `kl.py`. Tokens that both list in their top 20 keep their probability and the rest is one bin a side, so it is a lower bound; ± is the standard error over prompts.
