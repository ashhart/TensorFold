# Nemotron's Mamba and attention matrices from TFQ v6 shards on CUDA

Grades: `served_speed`, `served_exactness`. Date: 2026-12-31. Source commit: `dbca689850c823c5fe89a40c8f79e6738b5b5eec`, on main at `b4c1777e9fef616a3c6334780f6b105232875d4f`.

One GB10 (sm_121, 128 GB), CUDA 13.3, Zig 0.17.0. `third-intelligence/edama-petit-0.1-31b-a3b-nvfp4` at `0a91ae15d656f534bf12a52a15778ec50d080691`: 23 Mamba and 6 attention layers, whose matrices it stores in BF16.

## With the shards

| edama-petit 31B-A3B NVFP4, one GB10 | Matrices in BF16, as released (`main`) | In TFQ v6 (this head) | |
| --- | --- | --- | --- |
| Decode, one stream, `--no-drafts` | 59.4, 59.4 | 86.0, 85.9 | 1.45x |
| Decode, one stream, drafts copied from the context | 63.4, 63.1 | 88.4, 88.3 | 1.40x |
| 2 streams, all together | 91.8, 91.8 | 120.7, 120.4 | 1.31x |
| 4 streams, all together | 133.1, 133.2 | 159.1, 159.0 | 1.19x |
| 8 streams, all together | 186.7, 186.9 | 210.1, 210.5 | 1.13x |
| One stream, sampled at 1 | 59.8, 59.6 | 94.2, 94.0 | 1.58x |
| 8 streams, sampled at 1 | 186.2, 186.5 | 211.2, 211.4 | 1.13x |
| Prompt of 2,048 tokens, cold, tok/s | 6,516, 6,464, 6,436 | 6,730, 6,745 | 1.04x |
| Prompt of 8,192 tokens, cold, tok/s | 7,142, 7,131, 7,088 | 7,537, 7,549 | 1.06x |
| Prompt of 32,768 tokens, cold, tok/s | 6,242, 6,224, 6,201 | 6,534, 6,528 | 1.05x |
| These matrices on the GPU | 1.92 GiB | 0.72 GiB | |
| KL from the released matrices' answers | 0 | 0.026 ± 0.003 | best token the same: 96.98 % |

Two or more values are launches, in launch order; the servers took turns, `main` first and last. 1,080 replies of 48 requests: each checkpoint gives one token list a request, at every stream count, with and without drafts, over every launch. `speed.json` holds the launches' cells and the token hashes.

The answers differ between the two columns: they are two checkpoints.

| The same matrices, one stream, `--no-drafts` | BF16 | FP8 | TFQ v6 |
| --- | --- | --- | --- |
| Decode, tok/s | 59.4, 59.4 | 79.3, 79.0 | 86.0, 85.9 |
| Prompt of 2,048 tokens, cold, tok/s | 6,516, 6,464, 6,436 | 7,364, 7,360 | 6,730, 6,745 |
| Prompt of 8,192 tokens, cold, tok/s | 7,142, 7,131, 7,088 | 8,206, 8,171 | 7,537, 7,549 |
| Prompt of 32,768 tokens, cold, tok/s | 6,242, 6,224, 6,201 | 7,016, 7,002 | 6,534, 6,528 |
| KL from BF16's answers | 0 | 0.043 ± 0.007 | 0.026 ± 0.003 |

| All 58 matrices once, ms | BF16 | FP8 | TFQ v6 |
| --- | --- | --- | --- |
| 1 row | 8.6 | 4.6 | 3.9 |
| 8 rows | 8.6 | 4.6 | 3.9 |
| 16 rows | 8.7 | 4.7 | 4.4 |
| 512 rows | 24.0 | 15.7 | 17.9 |
| 4,096 rows | 181.9 | 111.6 | 138.9 |

## Without shards

| No shards, tok/s, in launch order | `main` | This head | This head against `main` |
| --- | --- | --- | --- |
| Decode, one stream, drafts copied from the context | 63.4, 63.1 | 63.1, 63.5 | +0.2% |
| 2 streams, all together | 91.8, 91.8 | 91.8, 92.1 | +0.1% |
| 4 streams, all together | 133.1, 133.2 | 133.2, 133.5 | +0.2% |
| 8 streams, all together | 186.7, 186.9 | 187.0, 186.9 | +0.1% |
| One stream, sampled at 1 | 59.8, 59.6 | 59.7, 59.9 | +0.2% |
| 8 streams, sampled at 1 | 186.2, 186.5 | 186.3, 186.2 | +0.0% |

`standard-pack.json`: 50.58 to 50.63 tok/s, +0.10 %, `main` against itself 0.73 %. Tokens are equal on every prompt, 5 in all, and `verify --allow-no-speedup` passes.

## Files

- `speed.json`: every launch's cells, and the token hash of every request on each checkpoint.
- `standard-pack.json`: `tools/perf_receipt.py run --draft --check-draft --pairs 2`, the released folder on `main` and on this commit.
- `gpu-tests.txt`: the device tests of this commit.
- `cut_mixers.py`: cuts the matrices for TFQ's converter.
- `kl.py`: runs `tools/quality_receipt` for the two checkpoints and makes the KL line.

## Again

```sh
mkdir cut shards
python3 cut_mixers.py CHECKPOINT cut/model.safetensors
tfq6-convert-cuda --input cut/model.safetensors --output shards --bits 6.0 --quality exact --eq sinkhorn --a8
tf-cuda-test nemotron-tfq6 shards cut
cp shards/*.tffp6 CHECKPOINT/
tensorfold-native serve CHECKPOINT --parallel 8 --context 8192 --prompt-cache-gib 0
python3 tools/bench_concurrent.py URL MODEL --levels 1,2,4,8 --temperatures 0 --tokens 256 --reps 1 --prompts tools/bench_prompts.json
```

The tables rotate `tools/bench_prompts.json` so that each of its 16 prompts leads once, and eight rotations at 2, 4 and 8 streams. Cold prompts are random token ids, `tools/bench_cache.py --require-cold`, three a length. The KL is over the 20 prompts of `tools/quality_receipt`'s own pack that force a reply (code, JSON, mathematics, prose, other languages, tool calls), 192 tokens each: the released checkpoint's greedy answers scored by both, through `kl.py`.
