# ERNIE 5.5: a verify round reads each attention projection once for all its streams

- Source tested: `d47ec1ba3c70ec0a3119672870bc4adc2e5485f7`, against main `9d872868c966da0cd5df96a07d9375ac81fe6925`. Neither server had `TF_ERNIE55_BATCH_FFN` or `TF_ERNIE55_HEAD_HALVES` set.
- Date: January 1 and January 2, 2027 (UTC). Grades: served speed and served exactness.
- Setup: `baidu/ERNIE-5.5-Flash-Preview` at revision `ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe`, two GB10s at TP=2 over RoCE, its bundled draft on, prompt cache off unless a section says otherwise, `--context 40960 --parallel 4 --no-thinking`, clock cap 2200 MHz, `vm.compaction_proactiveness` 0 on both.

## Four streams, the receipt

- Order: four fresh starts, one after another: main, head, head, main. Each ran the pack once unscored and once recorded.
- Measured: 39.399 tok/s on main and 47.181 on the head, +19.75%, summed over the four streams, three greedy and one seeded at temperature 0.8. The requests draft with the bundled DSpark drafter. The token hashes of the four prompts are the same on both; the pack's logprobs prompt is skipped, because this model does not serve logprobs.
- Record: [perf-receipt.json](perf-receipt.json), written by `tools/perf_receipt_multi.py` and checked by `tools/perf_receipt.py verify`.

| run | build | tok/s | round started (UTC) | file |
|---|---|---:|---|---|
| 1 | main | 39.410 | 2027-01-02T03:56:01Z | [record-1-main.json](record-1-main.json) |
| 2 | head | 47.193 | 2027-01-02T03:59:33Z | [record-2-head.json](record-2-head.json) |
| 3 | head | 47.169 | 2027-01-02T04:02:57Z | [record-3-head.json](record-3-head.json) |
| 4 | main | 39.387 | 2027-01-02T04:06:31Z | [record-4-main.json](record-4-main.json) |

## Every row

- Eight fresh starts: main, head, head, main, then head, main, main, head, so that a place in the order does not read as a change. Four starts of another change ran between them. [decode-rows.jsonl](decode-rows.jsonl) has one line a group, numbered by start in the order they ran. The first two groups of a start warm it up.
- [decode_rows.py](decode_rows.py) sends the groups. It is a tidied copy of the script I ran, checked to send the same requests in the same order. The short prompts are the 16 of `tools/bench_prompts.json`; the long ones are cut from TensorFold's own documents. A reply is 256 tokens, but for the row whose four replies are 32, 96, 160 and 256. "top_k 20" is `tools/bench_concurrent.py`'s sampling (`top_k` 20, `top_p` 0.95), "release" the release's own (`top_p` 0.95 alone), both at temperature 1 with a fixed seed for each stream. "no draft" is `"draft": false`.
- [decode_table.py](decode_table.py) reads the lines and prints the tables below, with Welch's degrees of freedom rounded down: a start's value is all of a row's tokens over all its seconds, tok/s summed over its streams.
- 1256 replies to 71 requests, 0 of them with more than one token hash.
- I set the lines before these starts. With two to four streams a row's mean is above main's and its 90% interval wholly above zero, and no single group is slower, that is, takes longer by the mean with a 90% interval wholly above zero. One stream should gain nothing here: a round at most 0.5% longer and its interval not wholly above zero, the interval of tokens a second not wholly below zero, and within the last four starts the head not more than 0.5% slower in both pairs, start 5 against 6 and start 8 against 7. Every row and group is inside. At one stream the number of rounds moves from start to start, because how many drafts a round tries depends on measured times, so the time a round is given beside the tokens a second.

### Two to four streams

| tokens a second | starts | main | head | change | 90% interval |
|---|---:|---:|---:|---:|---:|
| short 2 greedy | 4 + 4 | 43.41 | 47.73 | +9.94% | +9.51% to +10.37% |
| short 2 top_k 20 | 4 + 4 | 38.82 | 43.40 | +11.79% | +11.34% to +12.23% |
| short 2 release | 4 + 4 | 37.30 | 41.89 | +12.32% | +11.51% to +13.14% |
| short 4 greedy | 4 + 4 | 46.57 | 56.18 | +20.62% | +19.71% to +21.53% |
| short 4 top_k 20 | 4 + 4 | 41.87 | 51.03 | +21.86% | +21.28% to +22.45% |
| short 4 release | 4 + 4 | 39.35 | 47.73 | +21.30% | +20.22% to +22.38% |
| short 4 mixed | 4 + 4 | 45.85 | 55.17 | +20.33% | +19.55% to +21.10% |
| short 4 greedy, no draft | 4 + 4 | 24.40 | 41.95 | +71.92% | +71.44% to +72.39% |
| short 4 release, no draft | 4 + 4 | 23.23 | 38.72 | +66.64% | +66.37% to +66.90% |
| four of 32 to 256 | 4 + 4 | 41.55 | 48.65 | +17.09% | +15.85% to +18.33% |
| four after 8000 greedy | 4 + 4 | 19.53 | 22.30 | +14.18% | +13.71% to +14.65% |

### One stream

| tokens a second | starts | main | head | change | 90% interval |
|---|---:|---:|---:|---:|---:|
| short 1 greedy | 4 + 4 | 43.63 | 43.61 | -0.05% | -0.52% to +0.43% |
| short 1 top_k 20 | 4 + 4 | 37.85 | 37.98 | +0.36% | -0.98% to +1.69% |

### One stream, the time a round

| milliseconds | starts | main | head | change | 90% interval |
|---|---:|---:|---:|---:|---:|
| short 1 greedy | 4 + 4 | 79.72 | 79.86 | +0.17% | -0.09% to +0.43% |
| short 1 top_k 20 | 4 + 4 | 88.04 | 88.31 | +0.30% | -0.17% to +0.78% |

To run it again, inside a checkout of TensorFold that has this folder:

```
cd docs/receipts/ernie5_5-shared-attention
python3 decode_rows.py prompts TOKENIZER_JSON long.json
# for each start N in the order above, a fresh server of BUILD (main or head) with TF_SHARED_PRICE_LOG=1:
python3 decode_rows.py run http://127.0.0.1:8080 ../../../tools long.json start-N.jsonl N BUILD
cat start-*.jsonl > decode-rows.jsonl
python3 decode_table.py decode-rows.jsonl
```

## Where the drafts stop

- The price check can leave every stream of a shared round without a draft reserved for the next one. Since #12802 such a stream asks again after a wait. The counts are from the servers' price logs (`TF_SHARED_PRICE_LOG=1` in all eight starts), one value a start, lowest to highest, in [draft-stops.jsonl](draft-stops.jsonl). They cover the groups of this page alone, not the token checks that start 2 holds as well. A stretch is a run of shared rounds with the same number of streams, none of which ends with a draft reserved. The shared rounds in the first line include the price check's own trial rounds; the counts, seconds and stretches without a reserved draft leave them out. "Fresh" in the file and in the last line means that at least four of the eight rounds before the stretch, with that number of streams, reserved drafts.

| one start | main | head |
|---|---:|---:|
| shared rounds | 4251 to 4279 | 4521 to 4554 |
| of them, no stream reserves a draft for the next round | 42 to 60 | 118 to 174 |
| seconds in those rounds | 5.0 to 7.5 | 11.8 to 16.3 |
| the longest stretch of them | 7 | 7 |
| the longest fresh one | 7 | 7 |

## Token checks

- 30 replies equal the same request sent alone, and 30 sent alone equal the same request with `"draft": false`. None differs. All on the head, the first short prompts at one to four streams, greedy and with both samplings, in [exact-rows.jsonl](exact-rows.jsonl).
- With the prompt cache on, four prompts of about 8,000 tokens sent twice, greedy and then at temperature 1: all 8 second replies start from kept rows and have the first ones' tokens, and the greedy ones also those of the cache-off rows above. In [kept-rows.jsonl](kept-rows.jsonl).
- `ernie5_5-batch`, the CUDA test of the shared round, passes at two ranks on both machines.

## `tools/bench_openai.py`, one stream

- On starts 5 to 8. In [bench-openai.jsonl](bench-openai.jsonl).
- Each start sends a request three times, at temperature 1 with three seeds. "Medians" is the mean over the starts of `decode_tps_median`, "all replies" the mean of all six. The seeds' texts differ in how well drafts fit them, so at temperature 1 the median picks one text's speed. Each prompt, temperature and seed has the same token hash on both builds.

| prompt | temperature | medians: main, tok/s | head | change | all replies: main, tok/s | head | change |
|---|---:|---:|---:|---:|---:|---:|---:|
| fibonacci-raw | 0 | 59.29 | 59.86 | +0.97% | 59.29 | 59.88 | +0.99% |
| gpu-chat-no-think | 0 | 35.55 | 35.50 | -0.13% | 35.55 | 35.57 | +0.04% |
| fibonacci-raw | 1 | 49.27 | 49.24 | -0.07% | 47.07 | 46.91 | -0.35% |
| gpu-chat-no-think | 1 | 32.37 | 31.61 | -2.35% | 31.96 | 31.92 | -0.12% |

## One cold long prompt

- `tools/bench_cache.py --require-cold --streams 1`, prompt cache off, the drafter loaded, two fresh starts of each build in the order main, head, head, main, with two starts of another change between the two heads. Each prompt is sent three times to a start and read from its first token every time; no send reports cached rows. 32,000 is the longest this server's `--context 40960` takes of the usual sizes. In [cold-prompts.jsonl](cold-prompts.jsonl).

| prompt tokens | main, mean first token, ms | head | change | main, lowest to highest | head |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 1467.8 | 1464.4 | -0.23% | 1460.7 to 1474.9 | 1457.1 to 1472.2 |
| 8,000 | 6001.8 | 5986.9 | -0.25% | 5991.0 to 6011.4 | 5978.9 to 5995.7 |
| 32,000 | 27139.5 | 27075.9 | -0.23% | 27101.8 to 27172.4 | 27035.2 to 27101.3 |

## Start-up

- The whole load, read from the servers' logs over four starts of each build: 173.2 s on main and 172.8 s on the head.
