# Inkling 2 Mini's wide Metal tensor-unit prompt projections on an M5 Ultra

> **Historical measurements, before the rebase.** I measured these builds against `main` at `c62b146315`.
> I have not repeated the device checks or timings on the rebased branch. The JSON files retain the original
> measurements; the fixed pack does not verify the new head. I will refresh the receipts before submission.

Cold-prompt, decode and exactness receipts of `eb0d68fbbc61fde9381f7ab199c23d37c2bb8cea` against `main` `c62b146315718d81f5b3ca06e29d80afc4b04123`, measured on 2026-12-23 (UTC); the fixed challenge pack was measured again on 2026-12-24 (UTC) at `0eca59760297902f5168db4a8de205b44e79d38e`, the branch head before its receipt. One Apple M5 Ultra with Zig 0.17.0 (`zig build native -Dcpu=apple_m1`), macOS 27.0, and `thinkingmachines/Inkling-2-Mini@ed40e7da625f594fc9c4990f5f66be24873c22d7` served from local files. Every server was a fresh `tensorfold-native serve --prompt-cache-gib 0`, one process on the GPU at a time, started, measured and stopped by one script, with launches in the order main, branch, branch, main.

A changed kernel needs both opt-ins at one stream: `TF_INKLING2_UNIT_SUMS=1` takes the tensor-unit prompt projections and `TF_INK2_PREFILL_1024=1` takes 1,024-row prompt chunks, since a chunk is more than 512 rows only then (main's chunks are 256 rows, and beside another open stream a chunk is at most 256 rows). The prompts are the first 2,048, 8,192, 32,768 and 65,536 token IDs of Project Gutenberg ebook 1342 (Pride and Prejudice, the text between its start and end markers), tokenized by the served checkpoint's own tokenizer through `POST /tokenize` with `add_special_tokens` false; [`prompt-65536.json`](prompt-65536.json) holds the 65,536 and each shorter prompt is its prefix. Each request asks for 64 reply tokens at temperature 0 with seed 1234, `--context 66560`, and one unmeasured 2,048-token request on a later part of the text warms each server first.

## Cold prompts with both opt-ins

### `TF_INKLING2_UNIT_SUMS=1` and `TF_INK2_PREFILL_1024=1`, one stream

`tools/bench_cache.py --require-cold --repeats 1 --streams 1`, two launches a build and length, four in all in the order main, branch, branch, main, 3 requests a launch; a build's mean over its 6 requests, all of them single stream and cold.

| Prompt tokens | main tok/s | branch tok/s | change | main TTFT (s) | branch TTFT (s) | requests a build | replies with the same token hash |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2,048 | 2,521.8 | 3,245.2 | +28.69% | 0.812 | 0.631 | 6 and 6 | yes, one hash on both builds |
| 8,192 | 2,450.9 | 3,141.6 | +28.18% | 3.342 | 2.608 | 6 and 6 | yes, one hash on both builds |
| 32,768 | 2,154.5 | 2,671.3 | +23.99% | 15.209 | 12.267 | 6 and 6 | yes, one hash on both builds |
| 65,536 | 1,907.8 | 2,306.1 | +20.88% | 34.352 | 28.419 | 6 and 6 | yes, one hash on both builds |

Every request reported zero cached tokens: yes. `bench_cache.py --require-cold` qualified 16 of 16 reports.


## The same prompts where no changed kernel launches

### `TF_INKLING2_UNIT_SUMS=1` alone

Main's 256-row chunks take the narrow tensor-unit kernels, which this change does not touch.

| Prompt tokens | main tok/s | branch tok/s | change | main TTFT (s) | branch TTFT (s) | requests a build | replies with the same token hash |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2,048 | 1,714.9 | 1,710.7 | -0.25% | 1.194 | 1.197 | 6 and 6 | yes, one hash on both builds |
| 8,192 | 1,644.3 | 1,645.3 | +0.06% | 4.982 | 4.979 | 6 and 6 | yes, one hash on both builds |
| 32,768 | 1,435.1 | 1,434.2 | -0.06% | 22.833 | 22.848 | 6 and 6 | yes, one hash on both builds |
| 65,536 | 1,329.6 | 1,329.1 | -0.03% | 49.292 | 49.309 | 6 and 6 | yes, one hash on both builds |

Every request reported zero cached tokens: yes. `bench_cache.py --require-cold` qualified 16 of 16 reports.


### `TF_INK2_PREFILL_1024=1` alone

1,024-row chunks on the default kernels, which this change does not touch.

| Prompt tokens | main tok/s | branch tok/s | change | main TTFT (s) | branch TTFT (s) | requests a build | replies with the same token hash |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 32,768 | 1,188.4 | 1,188.5 | +0.01% | 27.574 | 27.570 | 6 and 6 | yes, one hash on both builds |

Every request reported zero cached tokens: yes. `bench_cache.py --require-cold` qualified 4 of 4 reports.


### The default path

Both switches unset: main's 256-row chunks on the default kernels.

| Prompt tokens | main tok/s | branch tok/s | change | main TTFT (s) | branch TTFT (s) | requests a build | replies with the same token hash |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 32,768 | 966.3 | 965.8 | -0.05% | 33.912 | 33.927 | 6 and 6 | yes, one hash on both builds |

Every request reported zero cached tokens: yes. `bench_cache.py --require-cold` qualified 4 of 4 reports.


## Decode

`tools/bench_openai.py --tokens 256 --reps 3 --temperatures 0`, two prompts a launch, two launches a build in the order main, branch, branch, main. The mean of the per-prompt medians of the token rate:

| Servers started with | main tok/s | branch tok/s | change | rows a build | same token hashes on both builds |
| --- | ---: | ---: | ---: | ---: | --- |
| both opt-ins | 28.49 | 28.31 | -0.65% | 4 and 4 | yes |
| `TF_INKLING2_UNIT_SUMS=1` alone | 28.35 | 28.30 | -0.16% | 4 and 4 | yes |

Decode launches no changed kernel. `--tokens 256` asks for 256 reply tokens at temperature 0 from a raw completion prompt and a chat prompt, with the server's default drafts (`copies only`).


## Concurrent equals solo

`tools/bench_concurrent.py --levels 1,4 --tokens 256 --reps 3 --temperatures 0 --alone --serial` on servers started with `--parallel 4 --context 32768`; a cell is one prompt at one stream count.

### Both opt-ins

- main, 2 launches, 8 cells: aggregate decode 28.3 to 28.7 tok/s at 1 stream and 122.7 to 125.9 tok/s at 4 streams; 0 failed and 0 unmeasured requests; a concurrent reply equals its solo run in 60 cells, differs in 0, failed in 0; a solo run equals its `"draft": false` run in 8, differs in 0, failed in 0.
- branch, 2 launches, 8 cells: aggregate decode 28.2 to 28.6 tok/s at 1 stream and 122.8 to 126.4 tok/s at 4 streams; 0 failed and 0 unmeasured requests; a concurrent reply equals its solo run in 60 cells, differs in 0, failed in 0; a solo run equals its `"draft": false` run in 8, differs in 0, failed in 0.


### `TF_INKLING2_UNIT_SUMS=1` alone

- main, 1 launch, 4 cells: aggregate decode 28.3 to 28.5 tok/s at 1 stream and 122.4 to 126.1 tok/s at 4 streams; 0 failed and 0 unmeasured requests; a concurrent reply equals its solo run in 30 cells, differs in 0, failed in 0; a solo run equals its `"draft": false` run in 4, differs in 0, failed in 0.
- branch, 1 launch, 4 cells: aggregate decode 25.5 to 26.1 tok/s at 1 stream and 108.6 to 112.5 tok/s at 4 streams; 0 failed and 0 unmeasured requests; a concurrent reply equals its solo run in 30 cells, differs in 0, failed in 0; a solo run equals its `"draft": false` run in 4, differs in 0, failed in 0.


In the second block one branch launch measured 9% to 11% below main under this tool for its whole three minutes, while `bench_openai` on the same server just before and the cold prompts just after were equal, and no other launch in either block differs. The server's own request log shows the same slower rounds and the same draft counters, so I read it as a transient on the machine, not the build; the first block is the repeated measurement.

### Four streams on an 8,192-token prompt with both opt-ins

`tools/bench_cache.py --prompt-file prompt-8192.json --expected-prompt-tokens 8192 --tokens 64 --repeats 1 --streams 4 --require-cold`.

- main: qualified True; the single-stream request reached its first token in 3.36 s and the 4 concurrent replies equal it in tokens 4 of 4; cached tokens reported [0].
- branch: qualified True; the single-stream request reached its first token in 2.62 s and the 4 concurrent replies equal it in tokens 4 of 4; cached tokens reported [0].


Beside other open streams a chunk is at most 256 rows, so the four concurrent replies take the narrow kernels while the single stream takes the changed ones.

### The same with `TF_INKLING2_UNIT_SUMS=1` alone

`tools/bench_cache.py --prompt-file prompt-8192.json --expected-prompt-tokens 8192 --tokens 64 --repeats 1 --streams 4 --require-cold`.

- main: qualified True; the single-stream request reached its first token in 5.00 s and the 4 concurrent replies equal it in tokens 4 of 4; cached tokens reported [0].
- branch: qualified True; the single-stream request reached its first token in 5.19 s and the 4 concurrent replies equal it in tokens 4 of 4; cached tokens reported [0].


## Fixed challenge pack

`tools/perf_receipt.py run --pairs 1` on `tools/receipt_prompts.json`, with `TF_INKLING2_UNIT_SUMS=1` in both servers' environment, wrote [`fixed-pack.json`](fixed-pack.json) at 2026-12-24T01:24:54Z (`receipt_sha256` `7016b79cb8e0d9be4e96b5f6888487e79d8b9814d824bc6ca0a1304c69983360`, `exactness_sha256` `21781bd5bbae0882f9bdf638382e090e64c7088ad5e6ef84675989820ae22ab1`). It measures main `c62b146315718d81f5b3ca06e29d80afc4b04123` against `0eca59760297902f5168db4a8de205b44e79d38e`, this change plus the ledger entry, the first receipts and their correction, whose engine source under `zig/` is `eb0d68fbbc`'s. Aggregate decode a round, in the order run: main 24.042, branch 24.339, branch 24.594, main 24.676 tok/s. Base against base noise 2.64%; mean 24.359 tok/s on main and 24.466 tok/s on the branch (+0.44%). The four rounds rose one after the other over the 47 minutes; the same pack on 2026-12-23, at `eb0d68fbbc`, measured 24.884 tok/s on main and 24.785 tok/s on the branch (-0.39%, base against base 0.01%) with the same token hashes. The replies to the pack's 5 scored prompts (four greedy, one seeded at temperature 0.8) have the same `token_sha256` on both builds for 5 of 5, and the planted control diverged: True.

The default speed gate does not pass on this pack, and it cannot: its five prompts are 62 to 149 characters, its figure is decode tok/s, and a changed kernel runs only on a prompt chunk of more than 512 rows. Integrity and exactness pass with `python3 tools/perf_receipt.py verify docs/receipts/inkling2-metal-wide-prefill/fixed-pack.json --allow-no-speedup --expect-base c62b146315718d81f5b3ca06e29d80afc4b04123 --expect-head 0eca59760297902f5168db4a8de205b44e79d38e`, and with `--expect-head` at the commit that adds this receipt, which changes `docs/receipts/` alone.


## Builds

- main `c62b146315718d81f5b3ca06e29d80afc4b04123`: `zig-out/native/bin/tensorfold-native`, SHA-256 `d863f58fc0a0b7ca039eaf2e56966ed2933c1c96d51483f1f38d9020a1011b17` on 2026-12-23 and `921f88c36d1bc2d7d42486c4740714d5fbaf1eec90b15ca9c693f9a6123bc374` for the fixed pack on 2026-12-24.
- branch `eb0d68fbbc61fde9381f7ab199c23d37c2bb8cea`: `zig-out/native/bin/tensorfold-native`, SHA-256 `9ece94c42ac7e00e7de0a42c974096e5ae1ad3dd46e09256a6d4ede06209d36c` on 2026-12-23; the fixed pack on 2026-12-24 ran `0eca59760297902f5168db4a8de205b44e79d38e`, SHA-256 `b4bf4597173a4b93fd0b6f4ea30b120b5c274b84a30deac77e9ca8764e1fdbdf`.

## Files

- `fixed-pack.json`: what `tools/perf_receipt.py run` wrote on the fixed challenge pack.
- `cold-both-opt-ins.json`, `cold-unit-sums-only.json`, `cold-1024-row-chunks-default-kernels.json` and `cold-default-path.json`: the `tools/bench_cache.py` reports, keyed `length-build-launch` (build `main` or `branch`; launch 1 or 2 of the order main, branch, branch, main).
- `decode.json` and `decode-unit-sums-only.json`: the `tools/bench_openai.py` reports, keyed `build-launch`.
- `concurrent.json` and `concurrent-unit-sums-only.json`: the `tools/bench_concurrent.py` reports, keyed `build-launch`, without each rep's `client_intervals`, `requests` and `comparisons` arrays (client timestamps and derived metrics, most of the bytes); the counters and token hashes stay.
- `concurrent-8192-4-streams.json` and `concurrent-8192-4-streams-unit-sums-only.json`: the four-stream `tools/bench_cache.py` reports, keyed `8192-build-launch`.
- `prompt-65536.json`: the 65,536 token IDs; the shorter prompts are its first 2,048, 8,192 and 32,768 IDs.

## Reproduce

One server at a time, built from the commit to measure, with `TF_INKLING2_UNIT_SUMS=1` and `TF_INK2_PREFILL_1024=1` in its environment for the first table:

```sh
tensorfold-native serve CHECKPOINT --host 127.0.0.1 --port 8080 --prompt-cache-gib 0 --no-update-check --context 66560
python3 tools/bench_cache.py http://127.0.0.1:8080 MODEL --prompt-file prompt-65536.json --expected-prompt-tokens 65536 \
  --tokens 64 --repeats 1 --streams 1 --require-cold --output cold-65536.json
python3 tools/perf_receipt.py verify docs/receipts/inkling2-metal-wide-prefill/fixed-pack.json --allow-no-speedup \
  --expect-base c62b146315718d81f5b3ca06e29d80afc4b04123 --expect-head 0eca59760297902f5168db4a8de205b44e79d38e
```

## Historical optimization ledger entry

**Inkling 2 Mini's wide prompt projections on the Metal tensor units.** Under `TF_INKLING2_UNIT_SUMS=1`, the wide
NVFP4 gate-up and down and the dense prompt projections summed K through a 256-thread threadgroup partial-sum fold.
Each simdgroup now sums its eighth of K as one ordered packet and the eight packets join in the fold's order, so
the FP32 sums are the same: 128 threads, no barrier and no threadgroup memory. The dense kernel takes two 16-row
blocks a simdgroup on one load of the weights. Wide NVFP4 expert calls (513 to 1,024 rows, 128 experts, top-k 8)
run one 32-pair band of an expert a threadgroup through a flat `(expert, band)` worklist. Raw BF16 kernel checks
against the checkpoint's weights: 0 differing values against the fold kernels (9,437,184 gate-up, 18,874,368 down,
103,893,312 dense and 42,208,349 worklist outputs). The default path launches no changed kernel. A changed kernel
needs both `TF_INKLING2_UNIT_SUMS=1` and `TF_INK2_PREFILL_1024=1` at one open stream: main's prompt chunks are
256 rows unless `TF_INK2_PREFILL_1024=1` makes them 1,024, and these kernels take only a chunk of more than 512
rows, so with `TF_INKLING2_UNIT_SUMS=1` alone the two builds measure the same.

These measurements predate the rebase. I used `c62b146315` for the main comparison; the rebased head still needs a fresh receipt.

| Family | Gain (measured) | Where |
| --- | --- | --- |
| inkling2 | against main c62b1463, with both switches at one stream, 6 cold requests a build and length: prefill 2,048 tokens 2,522 to 3,245 tok/s (+28.69%), 8,192 2,451 to 3,142 (+28.18%), 32,768 2,155 to 2,671 (+23.99%), 65,536 1,908 to 2,306 (+20.88%), tokens equal; with `TF_INKLING2_UNIT_SUMS=1` alone the two builds are level within 0.25%. Earlier, in the build these kernels were written in, where the tensor-unit kernels were on by default, and not against main: cold, 22 recorded prompts of 4K to 32K tokens, each change between two runs of the build before it: 32K and 4K prefill +8.1% and +8.9% (gate-up), +4.8% and +5.2% (down), +4.1% and +4.4% (dense), +14.1% and +15.4% (worklist); the four against the build before the first, in an earlier bracket: 32K 2,747 to 3,689 tok/s and 11.78 to 8.77 s to first token, 4K 2,994 to 4,139 tok/s; 2,816 of 2,816 serial FP32 logits rows and 14,080 of 14,080 greedy token ids the same. That bracket started from another build (2,747 tok/s at 32K against main's 2,155), so its 3,689 tok/s is not this change against main, which measures 2,671.3 tok/s at 32K. | M5 Ultra; `TF_INKLING2_UNIT_SUMS=1` and `TF_INK2_PREFILL_1024=1` at one stream for the figures against main |
